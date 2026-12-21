from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable
from typing import ClassVar, TypeAlias

import torch

from src.capabilities import Capability, Family
from src.exceptions import InvalidPerturbation
from src.interpretability.fidelity.metric import PerturbationMode
from src.interpretability.inputs import Attributions, ExplainInput
from src.recommenders.base import BaseRecommender


class Perturbation(ABC):
    """Strategy for perturbing an input by its top-``ke`` important positions.

    Concrete strategies are family-aware: ``apply`` dispatches on
    ``inp.family`` and produces a same-shape ``ExplainInput`` whose
    sequence / history reflects the perturbation. The same class also
    implements: meth:`apply_soft` for the learned-explainer training
    path — a differentiable mask-weighted variant of the hard
    perturbation — so eval and training share a single perturbation
    taxonomy.

    Attributes:
        mode: The :class:`PerturbationMode` this strategy implements. The
            evaluator unions ``metric.requires_modes`` across active
            metrics and only constructs strategies whose ``mode`` is in
            that union.
    """

    mode: ClassVar[PerturbationMode]

    def __init__(self, recommender: BaseRecommender) -> None:
        self.recommender = (
            recommender.module if hasattr(recommender, "module") else recommender
        )

    @abstractmethod
    def apply(self, inp: ExplainInput, attrs: Attributions, ke: int) -> ExplainInput:
        """Hard perturbation: remove / replace top-``ke`` positions.

        Args:
            inp: Original input (family-tagged).
            attrs: Importance scores from one explainer's
                :meth:`BaseExplainer.explain`.
            ke: Number of top-important positions to perturb.

        Returns:
            A new :class:`ExplainInput` with the perturbation applied.
        """

    def apply_soft(
            self, inp: ExplainInput, soft_mask: torch.Tensor, ke: int
    ) -> ExplainInput:
        """Soft / differentiable variant for learned-explainer training.

        Default implementation raises :class:`NotImplementedError`;
        concrete perturbations override when a differentiable analogue
        exists. The learned-explainer trainer routes through this method
        to keep the perturbation taxonomy unified with evaluation.
        """
        raise NotImplementedError(
            f"{type(self).__name__}.apply_soft is not implemented; "
            "the learned-explainer trainer cannot use this perturbation yet"
        )


    @staticmethod
    def _topk_positions(
            importance: torch.Tensor, ke: int
    ) -> torch.Tensor:
        """Return ``[B, ke]`` long indices of the top-``ke`` importance scores.

        PAD / inactive positions are expected to be ``-inf`` already; if
        the explainer left them finite this will pick them. The caller
        is responsible for masking before calling.
        """
        return importance.topk(ke, dim=-1).indices

    @staticmethod
    def _select_positions(
            reference: torch.Tensor,
            importance: torch.Tensor,
            explainable: torch.Tensor,
            ke: int,
            *,
            largest: bool,
    ) -> torch.Tensor:
        """Return a ``[B, D]``/``[B, L]`` bool mask over the ``ke``
        most/least important explainable positions per row.

        Family-agnostic: ``reference`` is only used for its shape/device
        (the HISTORY_VECTOR history tensor or the SEQUENTIAL input_ids
        tensor). Non-explainable positions are pushed to the far end of
        the sort (``-inf`` for ``largest=True``, ``+inf`` for
        ``largest=False``) so they're only ever picked when a row has
        fewer than ``ke`` explainable positions (short history/sequence)
        — the ``valid`` check then excludes those picks before
        scattering, so such rows never select a non-explainable position.
        """
        importance = importance.masked_fill(~explainable, float("-inf"))
        key = importance if largest else torch.where(
            importance > float("-inf"), importance, torch.full_like(importance, float("inf"))
        )
        idx = key.topk(ke, dim=-1, largest=largest).indices  # [B, ke]
        valid = importance.gather(1, idx) > float("-inf")  # [B, ke]
        mask = torch.zeros_like(reference, dtype=torch.bool)
        mask.scatter_(1, idx, valid)
        return mask

    @staticmethod
    def _left_pad_kept_tokens(
            input_ids: torch.Tensor, attention_mask: torch.Tensor, keep: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Gather each row's ``keep``-ed tokens and left-pad to the original length.

        Shared by the SEQUENTIAL paths of :class:`RetainPerturbation` and
        :class:`TruncateLeastPerturbation` — the same vectorised gather +
        left-pad :class:`TruncatePerturbation` performs inline.
        """
        B, L = input_ids.shape
        new_input_ids = torch.zeros_like(input_ids)
        new_attention_mask = torch.zeros_like(attention_mask)
        keep_counts = keep.sum(dim=1)
        for i in range(B):
            n = int(keep_counts[i].item())
            if n == 0:
                continue
            new_input_ids[i, L - n:] = input_ids[i][keep[i]]
            new_attention_mask[i, L - n:] = 1
        return new_input_ids, new_attention_mask


class TruncatePerturbation(Perturbation):
    """Remove the top-``ke`` important positions.

    SEQUENTIAL: drop those tokens, left-pad with the recommender's
    ``padding_idx`` (== ``0`` by convention here; the tokenizer always
    reserves slot 0)

    HISTORY_VECTOR: zero those columns in the multi-hot history vector
    (the user "never interacted with" those items).
    """

    mode = PerturbationMode.TRUNCATE

    def apply(self, inp: ExplainInput, attrs: Attributions, ke: int) -> ExplainInput:
        if inp.family is Family.SEQUENTIAL:
            return self._apply_sequential(inp, attrs, ke)
        return self._apply_history_vector(inp, attrs, ke)

    def _apply_sequential(
            self, inp: ExplainInput, attrs: Attributions, ke: int
    ) -> ExplainInput:
        assert inp.input_ids is not None and inp.attention_mask is not None
        input_ids = inp.input_ids
        attention_mask = inp.attention_mask
        importance = attrs.importance
        if importance.shape != input_ids.shape:
            raise InvalidPerturbation(
                self.mode.value,
                f"importance shape {tuple(importance.shape)} does not match "
                f"input_ids shape {tuple(input_ids.shape)}",
            )

        # Never perturb non-attributable positions (PAD, BERT4Rec [MASK]),
        # regardless of what the explainer scored there.
        explainable = inp.explainable_mask
        importance = importance.masked_fill(~explainable, float("-inf"))

        # Build a keep-mask by zeroing the top-ke positions per row.
        topk = self._topk_positions(importance, ke)  # [B, ke]
        keep = torch.ones_like(input_ids, dtype=torch.bool)
        batch_idx = torch.arange(input_ids.size(0), device=input_ids.device).unsqueeze(1)
        keep[batch_idx, topk] = False
        # Drop positions that were never valid to begin with, then force-keep
        # attended-but-non-attributable query tokens (BERT4Rec [MASK]) — a
        # large ke can push top-k onto them, but the model still needs them.
        keep = keep & (attention_mask != 0)
        keep = keep | ((attention_mask != 0) & ~explainable)

        # For each row: gather the kept tokens, left-pad to original length.
        B, L = input_ids.shape
        new_input_ids = torch.zeros_like(input_ids)
        new_attention_mask = torch.zeros_like(attention_mask)
        # Vectorised left-pad: sort `keep` descending so kept positions come
        # first per row, then flip so they land on the right (left-pad with 0).
        # We use a per-row count and scatter.
        # Note: this avoids the explicit Python loop in LXSR's pos_perturbation
        # (LXSR/src/explainers/fidelity_metrics.py:70-76).
        keep_counts = keep.sum(dim=1)
        for i in range(B):
            n = int(keep_counts[i].item())
            if n == 0:
                continue
            kept_tokens = input_ids[i][keep[i]]
            new_input_ids[i, L - n:] = kept_tokens
            new_attention_mask[i, L - n:] = 1
        return inp.replace_sequential(
            input_ids=new_input_ids, attention_mask=new_attention_mask
        )

    def _apply_history_vector(
            self, inp: ExplainInput, attrs: Attributions, ke: int
    ) -> ExplainInput:
        assert inp.history is not None
        history = inp.history
        importance = attrs.importance
        if importance.shape != history.shape:
            raise InvalidPerturbation(
                self.mode.value,
                f"importance shape {tuple(importance.shape)} does not match "
                f"history shape {tuple(history.shape)}",
            )
        # Never perturb non-explainable positions, regardless of what the
        # explainer scored there (mirrors `_apply_sequential`).
        zero_mask = self._select_positions(
            history, importance, inp.explainable_mask, ke, largest=True
        )
        new_history = history.masked_fill(zero_mask, 0.0)
        return inp.replace_history(history=new_history)

    def apply_soft(
            self, inp: ExplainInput, soft_mask: torch.Tensor, ke: int
    ) -> ExplainInput:
        """Soft truncate = multiplicative attenuation by ``soft_mask``.

        ``soft_mask`` is expected in ``[0, 1]``. SEQUENTIAL uses it to
        gate embeddings (caller must route through
        ``recommender.forward_from_emb``); HISTORY_VECTOR multiplies the
        history vector directly. ``ke`` is informational here — the soft
        path attenuates *all* positions proportionally and lets the
        learned mask concentrate near top-``ke`` via its training loss.
        """
        if inp.family is Family.HISTORY_VECTOR:
            assert inp.history is not None
            return inp.replace_history(history=inp.history * soft_mask)
        # Sequential soft truncation lives at the embedding layer — the
        # trainer composes (token_emb * soft_mask) and routes through
        # forward_from_emb. We return the input unchanged; the trainer
        # is responsible for the embedding-side gating.
        return inp


class SwapPerturbation(Perturbation):
    """Replace top-``ke`` positions with embedding-NN tokens / items.

    Requires :class:`Capability.SUPPORTS_EMBEDDING_INPUT`. Phase-2-Step-1
    raises :class:`InvalidPerturbation` when invoked — the embedding-NN
    lookup is wired in a follow-up commit. The class exists so the mode
    is reachable from configs and the registry tests the path end-to-end.
    """

    mode = PerturbationMode.SWAP

    def apply(self, inp: ExplainInput, attrs: Attributions, ke: int) -> ExplainInput:
        if Capability.SUPPORTS_EMBEDDING_INPUT not in self.recommender.capabilities:
            raise InvalidPerturbation(
                self.mode.value,
                f"recommender {type(self.recommender).__name__} lacks "
                f"SUPPORTS_EMBEDDING_INPUT",
            )
        raise InvalidPerturbation(
            self.mode.value,
            "embedding-NN swap is not implemented in Phase-2-Step-1; "
            "use mode='truncate' or 'swap_random' instead",
        )


class SwapRandomPerturbation(Perturbation):
    """Replace top-``ke`` positions with uniformly random catalog items.

    SEQUENTIAL: sample random (not pad) token ids and write them into the
    top-``ke`` positions (attention mask is preserved).

    HISTORY_VECTOR: flip top-``ke`` active positions OFF and turn the
    same number of previously-inactive positions ON, sampled uniformly.
    Preserves the user's interaction count, perturbing identity only.
    """

    mode = PerturbationMode.SWAP_RANDOM

    def apply(self, inp: ExplainInput, attrs: Attributions, ke: int) -> ExplainInput:
        if inp.family is Family.SEQUENTIAL:
            return self._apply_sequential(inp, attrs, ke)
        return self._apply_history_vector(inp, attrs, ke)

    def _apply_sequential(
            self, inp: ExplainInput, attrs: Attributions, ke: int
    ) -> ExplainInput:
        assert inp.input_ids is not None and inp.attention_mask is not None
        # Never overwrite non-attributable positions (PAD, BERT4Rec [MASK]).
        explainable = inp.explainable_mask
        importance = attrs.importance.masked_fill(~explainable, float("-inf"))
        topk = self._topk_positions(importance, ke)
        new_input_ids = inp.input_ids.clone()
        # Sample uniformly over [1, num_items] — slot 0 is PAD.
        num_items = self.recommender.num_items
        rand_items = torch.randint(
            low=1,
            high=num_items + 1,
            size=topk.shape,
            device=new_input_ids.device,
            dtype=new_input_ids.dtype,
        )
        batch_idx = torch.arange(
            new_input_ids.size(0), device=new_input_ids.device
        ).unsqueeze(1)
        # A large ke can push top-k onto -inf (non-attributable) slots; leave
        # those tokens intact and only swap genuinely attributable positions.
        writable = explainable[batch_idx, topk]
        new_input_ids[batch_idx, topk] = torch.where(
            writable, rand_items, new_input_ids[batch_idx, topk]
        )
        return inp.replace_sequential(
            input_ids=new_input_ids, attention_mask=inp.attention_mask
        )

    def _apply_history_vector(
            self, inp: ExplainInput, attrs: Attributions, ke: int
    ) -> ExplainInput:
        assert inp.history is not None
        history = inp.history
        topk = self._topk_positions(attrs.importance, ke)
        new_history = history.clone()
        batch_idx = torch.arange(history.size(0), device=history.device).unsqueeze(1)
        new_history[batch_idx, topk] = 0.0
        # Turn on the same number of previously-inactive positions per row.
        inactive_mask = new_history <= 0
        for i in range(new_history.size(0)):
            inactive_idx = inactive_mask[i].nonzero(as_tuple=False).squeeze(-1)
            if inactive_idx.numel() == 0:
                continue
            pick = inactive_idx[
                torch.randperm(inactive_idx.numel(), device=history.device)[:ke]
            ]
            new_history[i, pick] = 1.0
        return inp.replace_history(history=new_history)


class RetainPerturbation(Perturbation):
    """Keep only the top-``ke`` important positions, zero everything else.

    HISTORY_VECTOR: the multi-hot history vector reduced to just the
    top-``ke`` explained columns, used by INS@Ke.

    SEQUENTIAL: drop every attributable token except the top-``ke``,
    left-pad like :class:`TruncatePerturbation`. Attended-but-non-
    attributable tokens (BERT4Rec's trailing ``[MASK]``) are always kept
    — they're structurally required, not part of the explanation.
    """

    mode = PerturbationMode.RETAIN

    def apply(self, inp: ExplainInput, attrs: Attributions, ke: int) -> ExplainInput:
        if inp.family is Family.SEQUENTIAL:
            return self._apply_sequential(inp, attrs, ke)
        return self._apply_history_vector(inp, attrs, ke)

    def _apply_sequential(
            self, inp: ExplainInput, attrs: Attributions, ke: int
    ) -> ExplainInput:
        assert inp.input_ids is not None and inp.attention_mask is not None
        input_ids = inp.input_ids
        attention_mask = inp.attention_mask
        importance = attrs.importance
        if importance.shape != input_ids.shape:
            raise InvalidPerturbation(
                self.mode.value,
                f"importance shape {tuple(importance.shape)} does not match "
                f"input_ids shape {tuple(input_ids.shape)}",
            )
        explainable = inp.explainable_mask
        keep = self._select_positions(input_ids, importance, explainable, ke, largest=True)
        # Force-keep attended-but-non-attributable tokens (BERT4Rec [MASK]) —
        # `_select_positions` never marks them, but the model still needs them.
        keep = keep | ((attention_mask != 0) & ~explainable)
        new_input_ids, new_attention_mask = self._left_pad_kept_tokens(
            input_ids, attention_mask, keep
        )
        return inp.replace_sequential(
            input_ids=new_input_ids, attention_mask=new_attention_mask
        )

    def _apply_history_vector(
            self, inp: ExplainInput, attrs: Attributions, ke: int
    ) -> ExplainInput:
        assert inp.history is not None
        history = inp.history
        importance = attrs.importance
        if importance.shape != history.shape:
            raise InvalidPerturbation(
                self.mode.value,
                f"importance shape {tuple(importance.shape)} does not match "
                f"history shape {tuple(history.shape)}",
            )
        keep_mask = self._select_positions(
            history, importance, inp.explainable_mask, ke, largest=True
        )
        new_history = history.masked_fill(~keep_mask, 0.0)
        return inp.replace_history(history=new_history)


class TruncateLeastPerturbation(Perturbation):
    """Remove the bottom-``ke`` (least important, still-explainable) positions.

    Masks the ``ke`` LEAST-explaining active positions instead of the
    ``ke`` MOST-explaining ones. Used by NEG@Kr,Ke. As in upstream LXR's
    NEG protocol, a row with ``n < ke`` explainable positions loses all
    ``n`` of them.
    """

    mode = PerturbationMode.TRUNCATE_LEAST

    def apply(self, inp: ExplainInput, attrs: Attributions, ke: int) -> ExplainInput:
        if inp.family is Family.SEQUENTIAL:
            return self._apply_sequential(inp, attrs, ke)
        return self._apply_history_vector(inp, attrs, ke)

    def _apply_sequential(
            self, inp: ExplainInput, attrs: Attributions, ke: int
    ) -> ExplainInput:
        assert inp.input_ids is not None and inp.attention_mask is not None
        input_ids = inp.input_ids
        attention_mask = inp.attention_mask
        importance = attrs.importance
        if importance.shape != input_ids.shape:
            raise InvalidPerturbation(
                self.mode.value,
                f"importance shape {tuple(importance.shape)} does not match "
                f"input_ids shape {tuple(input_ids.shape)}",
            )
        remove = self._select_positions(
            input_ids, importance, inp.explainable_mask, ke, largest=False
        )
        keep = (attention_mask != 0) & ~remove
        new_input_ids, new_attention_mask = self._left_pad_kept_tokens(
            input_ids, attention_mask, keep
        )
        return inp.replace_sequential(
            input_ids=new_input_ids, attention_mask=new_attention_mask
        )

    def _apply_history_vector(
            self, inp: ExplainInput, attrs: Attributions, ke: int
    ) -> ExplainInput:
        assert inp.history is not None
        history = inp.history
        importance = attrs.importance
        if importance.shape != history.shape:
            raise InvalidPerturbation(
                self.mode.value,
                f"importance shape {tuple(importance.shape)} does not match "
                f"history shape {tuple(history.shape)}",
            )
        zero_mask = self._select_positions(
            history, importance, inp.explainable_mask, ke, largest=False
        )
        new_history = history.masked_fill(zero_mask, 0.0)
        return inp.replace_history(history=new_history)


_PERTURBATION_CLASSES: dict[PerturbationMode, type[Perturbation]] = {
    PerturbationMode.TRUNCATE: TruncatePerturbation,
    PerturbationMode.SWAP: SwapPerturbation,
    PerturbationMode.SWAP_RANDOM: SwapRandomPerturbation,
    PerturbationMode.RETAIN: RetainPerturbation,
    PerturbationMode.TRUNCATE_LEAST: TruncateLeastPerturbation,
}


def build_perturbation(
        mode: PerturbationMode | str, recommender: BaseRecommender
) -> Perturbation:
    mode_enum = PerturbationMode(mode) if isinstance(mode, str) else mode
    return _PERTURBATION_CLASSES[mode_enum](recommender)


PerturbationBuilder: TypeAlias = Callable[[BaseRecommender], Perturbation]

__all__ = [
    "Perturbation",
    "PerturbationBuilder",
    "RetainPerturbation",
    "SwapPerturbation",
    "SwapRandomPerturbation",
    "TruncateLeastPerturbation",
    "TruncatePerturbation",
    "build_perturbation",
]
