from __future__ import annotations

import warnings
from typing import List

import torch
import torch.nn as nn
import torch.utils.data

# captum is imported lazily (see ``_load_deepliftshap``) so a missing install
# only breaks this explainer's registration, not every other explainer's.
from src.capabilities import Capability, Family
from src.interpretability.base import BaseExplainer
from src.interpretability.cudnn_utils import no_cudnn_rnn_backward
from src.interpretability.inputs import Attributions, ExplainInput
from src.interpretability.registry import register_explainer
from src.recommenders.base import BaseRecommender


def _load_deepliftshap():
    """Import ``captum.attr.DeepLiftShap`` lazily so a missing install fails
    here, not at module import."""
    try:
        from captum.attr import DeepLiftShap
    except ImportError as e:  # pragma: no cover - exercised only without captum
        raise ImportError(
            "DeepLiftShapExplainer requires captum. Install it with "
            "`pip install captum`."
        ) from e
    return DeepLiftShap


class _SingleOutputWrapper(nn.Module):
    """Unwrap a tuple return so DeepLiftShap's ``target`` can index a plain score tensor."""

    def __init__(self, model: nn.Module) -> None:
        super().__init__()
        self.model = model

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.model(x)
        return out[0] if isinstance(out, tuple) else out


class _SeqEmbWrapper(nn.Module):
    """Maps token embeddings to catalog logits at the prediction position.

    DeepLiftShap expands the single explained row across N baselines, so
    ``forward`` receives ``emb`` of shape ``[n, L, H]``; the stored mask
    broadcasts to ``[n, L]`` since all baselines share this row's mask.
    """

    def __init__(
        self,
        recommender: BaseRecommender,
        attention_mask: torch.Tensor,
        last_pos: int,
    ) -> None:
        super().__init__()
        self.recommender = recommender
        self.attention_mask = attention_mask  # [1, L]
        self.last_pos = int(last_pos)

    def forward(self, emb: torch.Tensor) -> torch.Tensor:
        n = emb.size(0)
        mask = self.attention_mask.expand(n, -1)
        logits = self.recommender.forward_from_emb(emb, mask)  # [n, L, V]
        arange = torch.arange(n, device=logits.device)
        return logits[arange, self.last_pos]  # [n, V]


class DeepLiftShapExplainer(BaseExplainer):
    """DeepLiftShap (Captum) explainer for HISTORY_VECTOR and SEQUENTIAL models.

    HV: captum attributes the multi-hot ``history`` directly (batched).
    SEQ: captum attributes token *embeddings* per row; a wrapper maps
    embeddings -> logits at the prediction position, and per-token importance
    is the L2 norm of the embedding-space attribution.

    ``num_baselines`` is the only sampling knob — DeepLiftShap is rule-based,
    with no perturbation count and no integration steps. ``max_baseline_batch``
    is a memory-bounding cap only (how many baselines captum scores per
    ``attribute()`` call) — it has no effect on the attribution values
    themselves. ``device`` is only for explainer-allocated scratch;
    computation always uses the recommender's own device
    (``self._model_device``).
    """

    name = "shap"
    supported_families = frozenset({Family.HISTORY_VECTOR, Family.SEQUENTIAL})
    required_capabilities = frozenset({Capability.SUPPORTS_EMBEDDING_INPUT})
    is_dynamic: bool = False

    def __init__(
        self,
        recommender: BaseRecommender,
        *,
        device: torch.device | str = "cpu",
        num_baselines: int = 20,
        baseline_pool_size: int = 10,
        max_baseline_batch: int = 128,
        multiply_by_inputs: bool = True,
        data_loader: torch.utils.data.DataLoader | None = None,
        seed: int | None = None,
    ) -> None:
        super().__init__(recommender, device=device)

        if data_loader is None:
            raise ValueError(
                "DeepLiftShapExplainer requires data_loader (training dataloader) "
                "to be injected at runtime for baseline sampling."
            )
        if num_baselines < 2:
            raise ValueError(
                f"num_baselines must be >= 2 (captum DeepLiftShap requirement), "
                f"got {num_baselines}."
            )
        if baseline_pool_size < 1:
            raise ValueError(
                f"baseline_pool_size must be >= 1, got {baseline_pool_size}."
            )
        if max_baseline_batch < 2:
            raise ValueError(
                f"max_baseline_batch must be >= 2 (captum DeepLiftShap requirement "
                f"on each chunk), got {max_baseline_batch}."
            )

        # Fail fast (clear ImportError) here if captum is missing — not at import.
        self._dls_cls = _load_deepliftshap()

        self.num_baselines = num_baselines
        self.max_baseline_batch = max_baseline_batch
        self.multiply_by_inputs = multiply_by_inputs
        self._gen: torch.Generator | None = (
            torch.Generator().manual_seed(seed) if seed is not None else None
        )
        self._model_device = next(self.recommender.parameters()).device
        self._is_seq = self.recommender.family is Family.SEQUENTIAL
        self._padding_idx = int(getattr(self.recommender, "padding_idx", 0))
        self._has_mask_token = (
            Capability.HAS_MASK_TOKEN in self.recommender.capabilities
        )

        self._pool_flat = self._init_pool(data_loader, baseline_pool_size)

    # ── Baseline pool ─────────────────────────────────────────────────────────

    def _init_pool(
        self, data_loader: torch.utils.data.DataLoader, pool_size: int
    ) -> torch.Tensor:
        """Pre-sample ``pool_size`` batches and concatenate into one CPU tensor.

        HV: ``batch["history"]`` as float ``[total, V]``.
        SEQ: ``batch["inputs"]`` as long ``[total, L]``. Batches are each
        left-padded to their own batch-local max length by the dataloader, so
        different sampled batches can have different L; left-pad every batch
        up to the max L across the pool before concatenating.
        """
        key = "inputs" if self._is_seq else "history"
        rows: List[torch.Tensor] = []
        loader_iter = iter(data_loader)
        for _ in range(pool_size):
            try:
                batch = next(loader_iter)
            except StopIteration:
                loader_iter = iter(data_loader)
                batch = next(loader_iter)
            t = batch[key].cpu()
            rows.append(t if self._is_seq else t.float())
        if self._is_seq:
            max_len = max(r.shape[-1] for r in rows)
            rows = [self._left_pad(r, max_len, self._padding_idx) for r in rows]
        return torch.cat(rows, dim=0)

    def _sample_baselines(self, n: int) -> torch.Tensor:
        """Draw ``n`` distinct rows from the flattened pool (CPU tensor)."""
        total = self._pool_flat.size(0)
        if total >= n:
            idx = torch.randperm(total, generator=self._gen)[:n]
        else:
            warnings.warn(
                f"baseline pool has {total} rows < num_baselines={n}; "
                f"sampling with replacement.",
                stacklevel=2,
            )
            idx = torch.randint(total, (n,), generator=self._gen)
        return self._pool_flat[idx]

    @staticmethod
    def _chunk_bounds(n: int, max_batch: int) -> list[tuple[int, int]]:
        """Partition ``range(n)`` into contiguous chunks of size <= ``max_batch``,
        never leaving a trailing chunk of size 1 (captum's DeepLiftShap requires
        ``baselines.shape[0] > 1`` per call)."""
        bounds = [(s, min(s + max_batch, n)) for s in range(0, n, max_batch)]
        if len(bounds) > 1 and bounds[-1][1] - bounds[-1][0] == 1:
            bounds[-2:] = [(bounds[-2][0], bounds[-1][1])]
        return bounds

    def _attribute_chunked(self, dls, inputs: torch.Tensor,
                            baselines: torch.Tensor, target) -> torch.Tensor:
        """DeepLiftShap attribution with the baseline set chunked to bound the
        ~2*B*chunk-row activation memory some HV recommenders build in one
        forward (e.g. NCF's ``[rows, V, 2*hidden]`` interaction tensor,
        ``ncf.py`` ``forward()``). DeepLiftShap's per-input attribution is the
        *unweighted mean* of per-baseline DeepLift attributions (captum
        ``DeepLiftShap._compute_mean_across_baselines``); by linearity of the
        mean, combining per-chunk means via a size-weighted average over a
        partition of the baseline set reproduces the identical value (up to
        floating-point summation order) as one unchunked call over all
        baselines.
        """
        n = baselines.shape[0]
        if n <= self.max_baseline_batch:
            with torch.enable_grad():
                return dls.attribute(inputs, baselines=baselines, target=target)

        total = None
        with torch.enable_grad():
            for start, end in self._chunk_bounds(n, self.max_baseline_batch):
                chunk = baselines[start:end]
                weighted = dls.attribute(inputs, baselines=chunk, target=target) * (end - start)
                total = weighted if total is None else total + weighted
        return total / n

    # ── Core explain ──────────────────────────────────────────────────────────

    def explain(self, inp: ExplainInput, *, ke: int | None = None) -> Attributions:
        """Compute DeepLiftShap attributions for one batch (ke ignored)."""
        self.recommender.eval()  # determinism: VAE samples / Dropout off in eval
        if self._is_seq:
            return self._explain_seq(inp)
        return self._explain_hv(inp)

    # ── HISTORY_VECTOR branch (batched) ───────────────────────────────────────

    def _explain_hv(self, inp: ExplainInput) -> Attributions:
        dev = self._model_device
        history = inp.history.to(dev).float()          # [B, V]
        targets = inp.items_to_explain.to(dev)         # [B] long
        baselines = self._sample_baselines(self.num_baselines).to(dev).float()  # [N, V]

        dls = self._dls_cls(
            _SingleOutputWrapper(self.recommender),
            multiply_by_inputs=self.multiply_by_inputs,
        )
        # The evaluator runs under no_grad and the model is frozen; DeepLift needs
        # gradients w.r.t. the (captum-marked) input, so force grad locally
        # (handled inside _attribute_chunked).
        attr = self._attribute_chunked(dls, history, baselines, targets)  # [B, V]

        importance = attr.detach().masked_fill(
            ~inp.explainable_mask.to(dev), float("-inf")
        )
        return Attributions(importance=importance)

    # ── SEQUENTIAL branch (per-row) ───────────────────────────────────────────

    @no_cudnn_rnn_backward
    def _explain_seq(self, inp: ExplainInput) -> Attributions:
        dev = self._model_device
        input_ids = inp.input_ids.to(dev)              # [B, L]
        attention_mask = inp.attention_mask.to(dev)    # [B, L]
        targets = inp.items_to_explain.to(dev)         # [B]
        explainable = inp.explainable_mask.to(dev)     # [B, L] bool
        B, L = input_ids.shape

        importance = torch.full((B, L), float("-inf"), device=dev)

        for b in range(B):
            if not bool(explainable[b].any()):
                continue  # no attributable positions -> leave row -inf

            row_ids = input_ids[b]                                   # [L]
            row_mask = attention_mask[b]                             # [L]

            # captum requires input and baselines to share the sequence length.
            baseline_ids = self._sample_baselines(self.num_baselines).long()  # [N, cur_L]
            cur_L = baseline_ids.shape[1]
            Lc = max(L, cur_L)

            inp_ids_c = self._left_pad(row_ids, Lc, self._padding_idx).unsqueeze(0)  # [1, Lc]
            mask_c = self._left_pad(row_mask, Lc, 0).unsqueeze(0)                    # [1, Lc]
            baseline_ids = self._left_pad(baseline_ids, Lc, self._padding_idx).clone()  # [N, Lc]
            if self._has_mask_token:
                baseline_ids[:, -1] = int(row_ids[-1].item())  # preserve [MASK] query
            baseline_ids = baseline_ids.to(dev)

            # Prediction position from the padded mask (last non-PAD / [MASK] = Lc-1).
            last_pos = int(Lc - 1 - int(mask_c.flip(1).argmax(dim=1).item()))

            input_emb = self._embed_seq(inp_ids_c)                  # [1, Lc, H]
            baselines_emb = self._embed_seq(baseline_ids)           # [N, Lc, H]

            wrapper = _SeqEmbWrapper(self.recommender, mask_c, last_pos)
            dls = self._dls_cls(wrapper, multiply_by_inputs=self.multiply_by_inputs)
            attr = self._attribute_chunked(
                dls, input_emb, baselines_emb, int(targets[b].item())
            )  # [1, Lc, H]

            tok_imp = attr.detach().norm(dim=-1).squeeze(0)         # [Lc]
            tok_imp = tok_imp[Lc - L :]                             # back to original L positions
            if self._has_mask_token:
                tok_imp = tok_imp.clone()
                tok_imp[-1] = 0.0  # [MASK] query token is not an attributable item
            importance[b] = tok_imp

        importance = importance.masked_fill(~explainable, float("-inf"))
        return Attributions(importance=importance)

    # ── Helpers ───────────────────────────────────────────────────────────────

    def _embed_seq(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Embed token ids via the model's own entry point (transformers:
        ``embed_tokens``; GRU4Rec: ``embedding_layer()``). captum re-enables
        grad on the tensors it receives, so this is safe under no_grad()."""
        with torch.no_grad():
            if hasattr(self.recommender, "embed_tokens"):
                return self.recommender.embed_tokens(input_ids)
            return self.recommender.embedding_layer()(input_ids)

    @staticmethod
    def _left_pad(t: torch.Tensor, target_len: int, fill: int) -> torch.Tensor:
        """Left-pad the last dim up to ``target_len`` with ``fill``; never truncates."""
        cur = t.shape[-1]
        if cur >= target_len:
            return t
        pad_shape = t.shape[:-1] + (target_len - cur,)
        pad = torch.full(pad_shape, fill, dtype=t.dtype, device=t.device)
        return torch.cat((pad, t), dim=-1)


# ── Registry builder ──────────────────────────────────────────────────────────


@register_explainer("shap")
def _build_shap(
    recommender: BaseRecommender,
    params: dict,
    device: torch.device,
) -> DeepLiftShapExplainer:
    return DeepLiftShapExplainer(
        recommender,
        device=device,
        num_baselines=params.get("num_baselines", 20),
        baseline_pool_size=params.get("baseline_pool_size", 10),
        max_baseline_batch=params.get("max_baseline_batch", 128),
        multiply_by_inputs=params.get("multiply_by_inputs", True),
        data_loader=params.get("data_loader"),
        seed=params.get("seed"),
    )


__all__ = ["DeepLiftShapExplainer"]
