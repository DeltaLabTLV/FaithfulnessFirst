from __future__ import annotations

import torch

from src.interpretability.fidelity.metric import (
    FidelityMetric,
    PerturbationMode,
    register_fidelity_metric,
)
from src.trainers.metrics import _mask_pad


class CDCGAtKe(FidelityMetric):
    """CDCG@``ke`` — discounted score of ``items_to_explain`` after perturbation.

    Per user, the value is ``1 / log2(rank + 1)`` where ``rank`` is the
    1-indexed rank of ``items_to_explain`` in the perturbed scores. The
    streaming compute returns the mean across users. Lower means the
    explainer found important positions (the item-to-explain falls in rank
    after their removal).

    Matches LXSR's ``cdcg_ke`` semantics
    (``LXSR/src/explainers/fidelity_metrics.py:372``).

    ``supports_monotonic = True`` — the evaluator (when configured) feeds
    the per-user values to :func:`monotonic_aggregate`, which applies
    ``cummin`` along the ``ke`` axis per user. CDCG should be
    non-increasing as ``ke`` grows; the correction enforces it and
    matches the LXSR-paper protocol.
    """

    name = "cdcg_ke"
    depends_on_kr = False
    requires_modes = frozenset({PerturbationMode.TRUNCATE})
    supports_monotonic = True
    monotonic_reduction = "cummin"

    def __init__(self, modes: frozenset[PerturbationMode] | None = None) -> None:
        if modes is not None:
            self.requires_modes = modes  # type: ignore[misc]
        super().__init__()

    def per_user_values(
        self,
        *,
        orig_scores: torch.Tensor,  # noqa: ARG002 (CDCG uses only the perturbed rank)
        perturbed_scores: torch.Tensor,
        items_to_explain: torch.Tensor,
        ke: int,  # noqa: ARG002
        kr: int | None,  # noqa: ARG002 (depends_on_kr=False; the evaluator passes None)
    ) -> torch.Tensor:
        scores = _mask_pad(perturbed_scores)
        target_scores = scores.gather(1, items_to_explain.unsqueeze(1))
        # Rank (1-indexed) = number of strictly higher scores + 1.
        ranks = (scores > target_scores).sum(dim=1).to(torch.float64) + 1.0 #instead of argsort less memory
        #tied items don't count each other, so every item in a tie group gets the same rank
        dcg = 1.0 / torch.log2(ranks + 1.0)
        return dcg


@register_fidelity_metric("cdcg_ke")
def _build_cdcg_ke(params: dict) -> CDCGAtKe:
    raw_modes = params.get("modes")
    modes: frozenset[PerturbationMode] | None = None
    if raw_modes is not None:
        modes = frozenset(PerturbationMode(m) for m in raw_modes)
    return CDCGAtKe(modes=modes)


__all__ = ["CDCGAtKe"]
