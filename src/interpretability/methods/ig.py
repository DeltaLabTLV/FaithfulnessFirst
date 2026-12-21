from __future__ import annotations

import torch

from src.interpretability.methods.spinrec import SPINRecExplainer
from src.interpretability.registry import register_explainer
from src.recommenders.base import BaseRecommender


class IGExplainer(SPINRecExplainer):
    """Based on SpinRec's implementation"""
    name = "ig"


@register_explainer("ig")
def _build_ig(
    recommender: BaseRecommender,
    params: dict,
    device: torch.device,
) -> IGExplainer:
    return IGExplainer(
        recommender,
        device=device,
        num_steps=params.get("num_steps"),
        method="zeros",
        num_baseline_samples=0,
    )


__all__ = ["IGExplainer"]
