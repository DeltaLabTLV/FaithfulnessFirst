from __future__ import annotations

import torch

from src.capabilities import Family
from src.interpretability.base import BaseExplainer
from src.interpretability.inputs import Attributions, ExplainInput
from src.interpretability.registry import register_explainer
from src.recommenders.base import BaseRecommender


class ReverseExplainer(BaseExplainer):
    """Recency baseline: the most-recent interactions are the most important.

    Importance is the running count of valid positions
    (``cumsum(attention_mask)``); under the left-padding convention the
    rightmost (most recent) history item gets the largest finite score and
    the oldest gets the smallest. This encodes the prior "the recommendation
    is driven by recency" and is the second canonical sanity check alongside
    :class:`~src.interpretability.methods.random.RandomExplainer`.

    SEQUENTIAL only: a history-vector is an unordered multi-hot input with no
    position semantics, so there is nothing to reverse. Non-explainable
    positions (PAD, and BERT4Rec's trailing ``[MASK]`` query token — which
    would otherwise receive the *highest* cumulative score) get ``-inf`` via
    :attr:`ExplainInput.explainable_mask` so the perturbation top-k can never
    select them.

    Deterministic and stateless: ``explain`` ignores ``ke`` (``is_dynamic``
    stays ``False``) and requires no recommender capabilities.
    """

    name = "reverse"
    supported_families = frozenset({Family.SEQUENTIAL})

    def explain(self, inp: ExplainInput, *, ke: int | None = None) -> Attributions:
        assert inp.attention_mask is not None
        scores = torch.cumsum(inp.attention_mask, dim=1).to(torch.float32)
        scores = scores.masked_fill(~inp.explainable_mask, float("-inf"))
        return Attributions(importance=scores)


@register_explainer("reverse")
def _build_reverse(
    recommender: BaseRecommender,
    params: dict,
    device: torch.device,
) -> ReverseExplainer:
    return ReverseExplainer(recommender, device=device)


__all__ = ["ReverseExplainer"]
