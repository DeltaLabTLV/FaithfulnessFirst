from __future__ import annotations

import torch

from src.capabilities import Family
from src.interpretability.base import BaseExplainer
from src.interpretability.inputs import Attributions, ExplainInput
from src.interpretability.registry import register_explainer
from src.recommenders.base import BaseRecommender


class RandomExplainer(BaseExplainer):
    """Uniform-random importance over the explainable positions.

    Scores are uniform on :attr:`ExplainInput.explainable_mask` — the
    sequence's non-PAD positions (sequential), or the user's actual
    interactions ``history > 0`` (history-vector). Non-explainable positions
    (PAD, and BERT4Rec's trailing ``[MASK]`` query token) get ``-inf`` so the
    perturbation's top-k can never select them.

    The Random baseline is the canonical sanity check for the fidelity
    evaluator — any learned or principled explainer must beat it.

    Attributes:
        seed: If set, a per-call ``torch.Generator`` is seeded from
            ``seed + global_call_counter``. Most callers leave this
            ``None`` (each batch gets fresh randomness from the global
            PyTorch RNG, which the trainer's ``seed_everything`` already
            sets deterministically).
    """

    name = "random"
    supported_families = frozenset({Family.SEQUENTIAL, Family.HISTORY_VECTOR})

    def __init__(
        self,
        recommender: BaseRecommender,
        *,
        device: torch.device | str = "cpu",
        seed: int | None = None,
    ) -> None:
        super().__init__(recommender, device=device)
        self.seed = seed
        self._call_count = 0

    def explain(self, inp: ExplainInput, *, ke: int | None = None) -> Attributions:
        gen = self._maybe_generator(inp)
        explainable = inp.explainable_mask
        scores = torch.rand(
            explainable.shape,
            generator=gen,
            device=explainable.device,
        )
        scores = scores.masked_fill(~explainable, float("-inf"))
        return Attributions(importance=scores)

    def _maybe_generator(self, inp: ExplainInput) -> torch.Generator | None:
        if self.seed is None:
            return None
        device = (
            inp.input_ids.device  # type: ignore[union-attr]
            if inp.family is Family.SEQUENTIAL
            else inp.history.device  # type: ignore[union-attr]
        )
        gen = torch.Generator(device=device)
        gen.manual_seed(self.seed + self._call_count)
        self._call_count += 1
        return gen


@register_explainer("random")
def _build_random(
    recommender: BaseRecommender,
    params: dict,
    device: torch.device,
) -> RandomExplainer:
    return RandomExplainer(recommender, device=device, seed=params.get("seed"))


__all__ = ["RandomExplainer"]
