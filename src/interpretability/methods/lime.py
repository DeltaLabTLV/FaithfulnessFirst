from __future__ import annotations

import math

import numpy as np
import torch
from sklearn.linear_model import Ridge

from src.capabilities import Family
from src.interpretability.base import BaseExplainer
from src.interpretability.inputs import Attributions, ExplainInput
from src.interpretability.registry import register_explainer
from src.recommenders.base import BaseRecommender


class LimeExplainer(BaseExplainer):
    """LIME surrogate attribution, unified across both recommender families.

    LIME fits a sparse, locally-weighted *linear* model to the recommender's
    response around one input and reads the surrogate's coefficients as
    per-feature importances. This single class covers both families on one
    code path:

    * The interpretable features are the **explainable positions** only
      (``inp.explainable_mask`` — the user's actual history items, or the
      non-PAD / non-``[MASK]`` sequence tokens). Restricting the feature set
      this way is what lets us drop the upstream feature-selection pipeline
      (``forward_selection`` / ``lasso_path`` / ``highest_weights``): every
      candidate is already a real history item, and it is exactly the set the
      fidelity perturbations can touch.
    * Perturbations toggle features **OFF only** (never flip an unseen item
      on). SEQUENTIAL drops the toggled-off tokens and left-pads;
      HISTORY_VECTOR zeroes the toggled-off multi-hot columns.
    * The surrogate target is the recommender's **raw logit** for the
      explained item — the same quantity the fidelity metrics re-score — so
      no softmax/classification framing is used.
    * The surrogate is a locally-weighted ``sklearn`` ``Ridge`` (the
      ``lime`` pip package is not a dependency).

    LIME is inherently per-instance, so :meth:`explain` loops over the ``B``
    rows of the batch; each row fits its own surrogate over ``num_samples``
    binary perturbation masks. This is ``O(B * num_samples)`` recommender
    forward rows — chunked by ``max_forward_batch`` to bound activation
    memory. These forward passes happen *inside* ``explain`` and are not
    seen by the evaluator's per-batch recommender-call invariant.

    Attributes:
        num_samples: Perturbation samples per row, including the all-ones
            (original) sample at index 0.
        kernel_width: Width ``sigma`` of the exponential proximity kernel.
            ``None`` ⇒ auto ``max(0.75 * sqrt(d), 1.0)`` per row (``d`` =
            number of explainable features in that row).
        alpha: L2 regularization strength of the Ridge surrogate.
        keep_prob: Bernoulli probability that a feature stays ON in a
            sampled mask.
        max_forward_batch: Cap on perturbed rows scored per forward pass.
        seed: Optional base seed for reproducible mask sampling; ``None``
            uses the global PyTorch RNG.
    """

    name = "lime"
    supported_families = frozenset({Family.SEQUENTIAL, Family.HISTORY_VECTOR})
    required_capabilities = frozenset()
    is_dynamic = False
    requires_training = False

    _KERNEL_WIDTH_FLOOR = 1.0

    def __init__(
        self,
        recommender: BaseRecommender,
        *,
        device: torch.device | str = "cpu",
        num_samples: int = 40,
        kernel_width: float | None = None,
        alpha: float = 1.0,
        keep_prob: float = 0.5,
        max_forward_batch: int = 512,
        seed: int | None = None,
    ) -> None:
        super().__init__(recommender, device=device)
        self.num_samples = num_samples
        self.kernel_width = kernel_width
        self.alpha = alpha
        self.keep_prob = keep_prob
        self.max_forward_batch = max_forward_batch
        self.seed = seed
        self._call_count = 0

    def explain(self, inp: ExplainInput, *, ke: int | None = None) -> Attributions:
        """Fit a per-row LIME surrogate and return its coefficients as importance.

        Args:
            inp: The batch's input. Either family is accepted.
            ke: Ignored — LIME is static (``is_dynamic=False``).

        Returns:
            :class:`Attributions` whose ``importance`` is ``[B, L]``
            (SEQUENTIAL) or ``[B, num_items+1]`` (HISTORY_VECTOR). Each
            explainable position holds its Ridge coefficient; every other
            position is ``-inf`` so the perturbation top-k can never select it.
        """
        explainable = inp.explainable_mask  # [B, F] bool, on the input's device
        importance = torch.full(
            explainable.shape,
            float("-inf"),
            dtype=torch.float32,
            device=explainable.device,
        )
        gen = self._maybe_generator(explainable.device)
        for b in range(inp.batch_size):
            feat_idx = explainable[b].nonzero(as_tuple=False).squeeze(-1)  # [d]
            d = int(feat_idx.numel())
            z = self._sample_masks(d, explainable.device, gen)  # [S, d] {0,1}
            y = self._score(inp, b, feat_idx, z)  # [S] raw logits
            w = self._kernel_weights(z, d)  # [S] proximity weights
            coefs = self._fit_surrogate(z, y, w)  # np.ndarray [d]
            importance[b, feat_idx] = torch.from_numpy(coefs).to(
                importance.device, importance.dtype
            )
        return Attributions(importance=importance)

    def _maybe_generator(self, device: torch.device) -> torch.Generator | None:
        """Return a seeded generator (advanced per call) or ``None``.

        Mirrors :class:`~src.interpretability.methods.random.RandomExplainer`
        so a fixed ``seed`` yields reproducible masks regardless of batch
        order; ``None`` defers to the global RNG that the trainer already
        seeds.
        """
        if self.seed is None:
            return None
        gen = torch.Generator(device=device)
        gen.manual_seed(self.seed + self._call_count)
        self._call_count += 1
        return gen

    def _sample_masks(
        self, d: int, device: torch.device, gen: torch.Generator | None
    ) -> torch.Tensor:
        """Sample ``[num_samples, d]`` binary masks (1=keep feature).

        Row 0 is forced to all-ones — the unperturbed instance — so the
        surrogate always sees the original logit as an anchor.
        """
        probs = torch.full((self.num_samples, d), self.keep_prob, device=device)
        z = torch.bernoulli(probs, generator=gen)
        z[0] = 1.0
        return z

    def _score(
        self,
        inp: ExplainInput,
        b: int,
        feat_idx: torch.Tensor,
        z: torch.Tensor,
    ) -> torch.Tensor:
        """Recommender raw logit of the explained item for each mask in ``z``.

        Builds all ``S`` perturbed inputs for row ``b``, then scores them in
        chunks of ``max_forward_batch`` to bound the ``[chunk, V]`` activation
        memory on large catalogs. Runs under ``torch.no_grad`` — LIME is
        forward-only.
        """
        item = inp.items_to_explain[b]  # 0-dim item id
        uid = inp.user_ids[b]
        if inp.family is Family.SEQUENTIAL:
            ids, attn = self._perturb_sequential(inp, b, feat_idx, z)
        else:
            history = self._perturb_history(inp, b, feat_idx, z)

        out: list[torch.Tensor] = []
        with torch.no_grad():
            for start in range(0, self.num_samples, self.max_forward_batch):
                end = min(start + self.max_forward_batch, self.num_samples)
                n = end - start
                if inp.family is Family.SEQUENTIAL:
                    batch = {
                        "user_id": uid.expand(n),
                        "inputs": ids[start:end],
                        "attention_mask": attn[start:end],
                        # 1-D labels ⇒ full_sort_predict reads the query
                        # position via gather_last_hidden.
                        "labels": item.expand(n),
                    }
                else:
                    batch = {
                        "user_id": uid.expand(n),
                        "history": history[start:end],
                        "target": item.expand(n),
                    }
                scores, _ = self.recommender.full_sort_predict(batch)  # [n, V]
                out.append(scores[:, item])
        return torch.cat(out)  # [S]

    def _perturb_sequential(
        self,
        inp: ExplainInput,
        b: int,
        feat_idx: torch.Tensor,
        z: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Build ``[S, L]`` perturbed token ids + attention mask for row ``b``.

        Vectorised, many-masks-per-row analogue of
        :meth:`TruncatePerturbation._apply_sequential`
        (``src/interpretability/fidelity/perturbations.py``): attended-but-
        non-attributable tokens (BERT4Rec's trailing ``[MASK]``) are always
        kept, PAD is never kept, and the kept tokens are gathered to the right
        end (left-pad with PAD=0) so ``gather_last_hidden`` reads the correct
        query position under the eval collate's left-padding convention.
        """
        assert inp.input_ids is not None and inp.attention_mask is not None
        ids = inp.input_ids[b]  # [L]
        attn = inp.attention_mask[b]  # [L]
        explainable_b = inp.explainable_mask[b]  # [L] bool
        L = ids.shape[0]
        S = z.shape[0]

        valid = attn != 0
        forced = valid & ~explainable_b  # attended but non-attributable (e.g. [MASK])
        keep = forced.unsqueeze(0).expand(S, L).clone()  # [S, L] bool
        keep[:, feat_idx] = z.bool()
        keep &= valid.unsqueeze(0)  # defensive: never resurrect a PAD slot

        # Stable sort puts kept tokens (True=1) last, preserving their order,
        # so they land on the right; everything else collapses to the left.
        order = torch.argsort(keep.to(torch.int8), dim=1, stable=True)  # [S, L]
        sorted_keep = torch.gather(keep, 1, order)  # [F..F, T..T] per row
        gathered = torch.gather(ids.unsqueeze(0).expand(S, L), 1, order)
        new_ids = torch.where(sorted_keep, gathered, torch.zeros_like(gathered))
        new_attn = sorted_keep.to(attn.dtype)
        return new_ids, new_attn

    def _perturb_history(
        self,
        inp: ExplainInput,
        b: int,
        feat_idx: torch.Tensor,
        z: torch.Tensor,
    ) -> torch.Tensor:
        """Build ``[S, num_items+1]`` perturbed histories for row ``b``.

        Each sample zeroes the multi-hot columns whose feature mask is 0 (the
        user "never interacted with" those items in that sample).
        """
        assert inp.history is not None
        S = z.shape[0]
        history = inp.history[b].unsqueeze(0).repeat(S, 1)  # [S, V], mutable copy
        history[:, feat_idx] = history[:, feat_idx] * z.to(history.dtype)
        return history

    def _kernel_weights(self, z: torch.Tensor, d: int) -> torch.Tensor:
        """Exponential proximity weights from Hamming distance to the original.

        Distance is the **fraction** of features removed in each sample
        (normalized Hamming distance in ``[0, 1]``, the same convention
        upstream LIME's ``distance_metric='hamming'`` uses); the weight is
        ``exp(-(D / sigma) ** 2)``. ``sigma`` is ``kernel_width`` if set, else
        the auto ``max(0.75 * sqrt(d), floor)`` default — calibrated for the
        fractional distance, so the count must be divided by ``d`` to match its
        scale (otherwise every non-anchor sample's weight underflows to ~0 and
        the surrogate collapses onto the all-ones anchor).
        """
        distance = (d - z.sum(dim=1)) / max(d, 1)  # [S] fraction removed in [0, 1]
        sigma = (
            self.kernel_width
            if self.kernel_width is not None
            else max(0.75 * math.sqrt(d), self._KERNEL_WIDTH_FLOOR)
        )
        return torch.exp(-((distance / sigma) ** 2))

    def _fit_surrogate(
        self, z: torch.Tensor, y: torch.Tensor, w: torch.Tensor
    ) -> np.ndarray:
        """Fit the locally-weighted Ridge surrogate; return its ``[d]`` coefficients.

        The fit runs on CPU/NumPy. Ridge's L2 penalty + intercept keep it
        stable when a feature column is constant across samples or the target
        has near-zero variance (it simply returns near-zero coefficients).
        """
        z_np = z.detach().cpu().numpy().astype(np.float64)
        y_np = y.detach().cpu().numpy().astype(np.float64)
        w_np = w.detach().cpu().numpy().astype(np.float64)
        model = Ridge(alpha=self.alpha, fit_intercept=True)
        model.fit(z_np, y_np, sample_weight=w_np)
        return model.coef_


@register_explainer("lime")
def _build_lime(
    recommender: BaseRecommender,
    params: dict,
    device: torch.device,
) -> LimeExplainer:
    return LimeExplainer(
        recommender,
        device=device,
        num_samples=params.get("num_samples", 40),
        kernel_width=params.get("kernel_width"),
        alpha=params.get("alpha", 1.0),
        keep_prob=params.get("keep_prob", 0.5),
        max_forward_batch=params.get("max_forward_batch", 512),
        seed=params.get("seed"),
    )


__all__ = ["LimeExplainer"]
