from __future__ import annotations

import torch

from src.interpretability.fidelity.metric import (
    FidelityMetric,
    PerturbationMode,
    register_fidelity_metric,
)
from src.trainers.metrics import _mask_pad


class INSCDCGAtKe(FidelityMetric):
    """INS-CDCG@``ke`` — discounted rank of the target on the RETAIN-perturbed input.

    Rank-based counterpart of ``ins_ke``: per user, the value is
    ``1 / log2(rank + 1)`` where ``rank`` is the 1-indexed rank of
    ``items_to_explain`` in the scores of the retained-only input (the
    top-``ke`` most-explaining history items kept, everything else
    dropped). Higher means the small retained subset alone is enough for
    the model to re-rank the target near the top — higher fidelity.

    Unlike ``ins_ke`` this reads the rank rather than the target's
    probability, so it is bounded in ``(0, 1]`` and insensitive to
    probability-scale effects (e.g. the >1 INS ratios softmax models can
    produce when a short focused history sharpens the distribution).

    ``supports_monotonic = True`` with ``cummax``: retaining more items
    should only improve the achievable rank, so the headline reads "best
    discounted rank achieved up to this budget" — the same direction as
    ``ins_ke``.
    """

    name = "ins_cdcg_ke"
    depends_on_kr = False
    requires_modes = frozenset({PerturbationMode.RETAIN})
    supports_monotonic = True
    monotonic_reduction = "cummax"

    def __init__(self, modes: frozenset[PerturbationMode] | None = None) -> None:
        if modes is not None:
            self.requires_modes = modes  # type: ignore[misc]
        super().__init__()

    def per_user_values(
        self,
        *,
        orig_scores: torch.Tensor,  # noqa: ARG002 (rank is read on the retained input only)
        perturbed_scores: torch.Tensor,
        items_to_explain: torch.Tensor,
        ke: int,  # noqa: ARG002
        kr: int | None,  # noqa: ARG002 (depends_on_kr=False; the evaluator passes None)
    ) -> torch.Tensor:
        scores = _mask_pad(perturbed_scores)
        target_scores = scores.gather(1, items_to_explain.unsqueeze(1))
        # Rank (1-indexed) = number of strictly higher scores + 1; ties don't
        # count each other (same convention as cdcg_ke).
        ranks = (scores > target_scores).sum(dim=1).to(torch.float64) + 1.0
        return 1.0 / torch.log2(ranks + 1.0)


@register_fidelity_metric("ins_cdcg_ke")
def _build_ins_cdcg_ke(params: dict) -> INSCDCGAtKe:
    raw_modes = params.get("modes")
    modes: frozenset[PerturbationMode] | None = None
    if raw_modes is not None:
        modes = frozenset(PerturbationMode(m) for m in raw_modes)
    return INSCDCGAtKe(modes=modes)


__all__ = ["INSCDCGAtKe"]
