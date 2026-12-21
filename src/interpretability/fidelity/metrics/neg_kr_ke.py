from __future__ import annotations

import torch

from src.interpretability.fidelity.metric import (
    FidelityMetric,
    PerturbationMode,
    register_fidelity_metric,
)
from src.trainers.metrics import _mask_pad


class NEGAtKrKe(FidelityMetric):
    """NEG@(k_r, k_e) — fraction where the item-to-explain survives top-``kr``
    after removing the ``ke`` LEAST-explaining items.

    Per user, the value is ``1`` iff ``items_to_explain`` is in the
    top-``kr`` of the TRUNCATE_LEAST-perturbed scores (the ``ke`` least
    important, still-explainable history items removed), ``0`` otherwise.
    Higher means the explained item survives removal of unimportant
    data, i.e. the explainer correctly identified those items as
    non-explaining — higher fidelity.

    Structural analogue of ``pos_kr_ke`` with the mask direction inverted
    (bottom-``ke`` instead of top-``ke``).
    """

    name = "neg_kr_ke"
    depends_on_kr = True
    requires_modes = frozenset({PerturbationMode.TRUNCATE_LEAST})
    supports_monotonic = True
    monotonic_reduction = "cummin"

    def __init__(self, modes: frozenset[PerturbationMode] | None = None) -> None:
        if modes is not None:
            self.requires_modes = modes  # type: ignore[misc]
        super().__init__()

    def per_user_values(
        self,
        *,
        orig_scores: torch.Tensor,  # noqa: ARG002 (NEG doesn't read original scores)
        perturbed_scores: torch.Tensor,
        items_to_explain: torch.Tensor,
        ke: int,  # noqa: ARG002 (ke is the evaluator's loop variable; aggregation is across users)
        kr: int | None,
    ) -> torch.Tensor:
        if kr is None:
            raise ValueError("NEG@(kr, ke) requires kr; got kr=None")
        scores = _mask_pad(perturbed_scores)
        topk = scores.topk(kr, dim=-1).indices  # [B, kr]
        hits = (topk == items_to_explain.unsqueeze(-1)).any(dim=-1)
        return hits.to(torch.float64)


@register_fidelity_metric("neg_kr_ke")
def _build_neg_kr_ke(params: dict) -> NEGAtKrKe:
    raw_modes = params.get("modes")
    modes: frozenset[PerturbationMode] | None = None
    if raw_modes is not None:
        modes = frozenset(PerturbationMode(m) for m in raw_modes)
    return NEGAtKrKe(modes=modes)


__all__ = ["NEGAtKrKe"]
