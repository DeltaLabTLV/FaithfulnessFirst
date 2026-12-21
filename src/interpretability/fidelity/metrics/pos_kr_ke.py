from __future__ import annotations

import torch

from src.interpretability.fidelity.metric import (
    FidelityMetric,
    PerturbationMode,
    register_fidelity_metric,
)
from src.trainers.metrics import _mask_pad


class POSAtKrKe(FidelityMetric):
    """POS@(k_r, k_e) — fraction where the item-to-explain survives top-``kr``.

    Per user, the value is ``1`` iff ``items_to_explain`` is in the top-``kr``
    of the perturbed scores, ``0`` otherwise. The streaming compute returns
    the mean across users. Lower means the explainer found important
    positions (after their removal the model can no longer recover the
    original recommendation).


    ``supports_monotonic = True`` — the evaluator (when configured) feeds
    the per-user values to :func:`monotonic_aggregate`, which applies
    ``cummin`` along the ``ke`` axis per user. Once the explainer
    "succeeds" (target dropped out → ``0``) at some ``ke=k``, success
    propagates to every ``ke' > k``.

    Attributes:
        requires_modes: ``{TRUNCATE}`` by default; passing
            ``modes={"truncate","swap_random"}`` to the builder unions
            them so the evaluator computes both perturbations.
    """

    name = "pos_kr_ke"
    depends_on_kr = True
    requires_modes = frozenset({PerturbationMode.TRUNCATE})
    supports_monotonic = True
    monotonic_reduction = "cummin"

    def __init__(self, modes: frozenset[PerturbationMode] | None = None) -> None:
        if modes is not None:
            # Per-instance override of the class-level set so a config can
            # request alternate perturbation modes without subclassing.
            self.requires_modes = modes  # type: ignore[misc]
        super().__init__()

    def per_user_values(
        self,
        *,
        orig_scores: torch.Tensor,  # noqa: ARG002 (POS doesn't read original scores)
        perturbed_scores: torch.Tensor,
        items_to_explain: torch.Tensor,
        ke: int,  # noqa: ARG002 (ke is the evaluator's loop variable; aggregation is across users)
        kr: int | None,
    ) -> torch.Tensor:
        if kr is None:
            raise ValueError("POS@(kr, ke) requires kr; got kr=None")
        scores = _mask_pad(perturbed_scores)
        topk = scores.topk(kr, dim=-1).indices  # [B, kr]
        hits = (topk == items_to_explain.unsqueeze(-1)).any(dim=-1)
        return hits.to(torch.float64)


@register_fidelity_metric("pos_kr_ke")
def _build_pos_kr_ke(params: dict) -> POSAtKrKe:
    raw_modes = params.get("modes")
    modes: frozenset[PerturbationMode] | None = None
    if raw_modes is not None:
        modes = frozenset(PerturbationMode(m) for m in raw_modes)
    return POSAtKrKe(modes=modes)


__all__ = ["POSAtKrKe"]
