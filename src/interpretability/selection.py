from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import replace as dc_replace
from typing import Callable, ClassVar, List, TypeAlias

import torch

from src.datasets.tokenizer import PAD_IDX
from src.interpretability.fidelity.perturbations import (
    RetainPerturbation,
    TruncatePerturbation,
)
from src.interpretability.inputs import Attributions, ExplainInput
from src.recommenders.base import BaseRecommender

_EPS = 1e-12


class UnknownSelectionObjective(KeyError):
    """Raised when a selection-objective name is not in the registry."""

    def __init__(self, name: str, available: list[str]) -> None:
        super().__init__(name)
        self.name = name
        self.available = available

    def __str__(self) -> str:
        return (
            f"Unknown selection objective {self.name!r}. "
            f"Available: {sorted(self.available)}"
        )


class SelectionObjective(ABC):
    """Criterion a search/selection explainer optimizes over candidate sets.

    One abstraction serves three consumers: candidate audition (spinrec,
    lxr_itf), subset search (pls, oracle), and budget accounting. The
    objective declares which counterfactual probes it needs;
    :attr:`probes_per_candidate` is the ``c`` in the iso-budget formulas.

    Attributes:
        name: Registry key (``del`` / ``ins`` / ``hm``).
        needs_truncate: Whether scoring reads the TRUNCATE-probe CDCG.
        needs_retain: Whether scoring reads the RETAIN-probe CDCG.
    """

    name: ClassVar[str]
    needs_truncate: ClassVar[bool]
    needs_retain: ClassVar[bool]

    @property
    def probes_per_candidate(self) -> int:
        return int(self.needs_truncate) + int(self.needs_retain)

    @abstractmethod
    def score(
        self,
        cdcg_trunc: torch.Tensor | None,
        cdcg_retain: torch.Tensor | None,
    ) -> torch.Tensor:
        """Per-candidate value, higher = better. Unneeded probes arrive as None."""


class DeletionObjective(SelectionObjective):
    """Necessity-only: the explained item should fall furthest when removed."""

    name = "del"
    needs_truncate = True
    needs_retain = False

    def score(self, cdcg_trunc, cdcg_retain):
        return -cdcg_trunc


class InsertionObjective(SelectionObjective):
    """Sufficiency-only: the retained-only input should rank the item highest."""

    name = "ins"
    needs_truncate = False
    needs_retain = True

    def score(self, cdcg_trunc, cdcg_retain):
        return cdcg_retain


class HarmonicMeanObjective(SelectionObjective):
    """Harmonic mean of the two qualities; punishes lopsided candidates."""

    name = "hm"
    needs_truncate = True
    needs_retain = True

    def score(self, cdcg_trunc, cdcg_retain):
        a = (1.0 - cdcg_trunc).clamp_min(_EPS)
        b = cdcg_retain.clamp_min(_EPS)
        return 2.0 * a * b / (a + b)


_REGISTRY: dict[str, type[SelectionObjective]] = {
    cls.name: cls
    for cls in (
        DeletionObjective,
        InsertionObjective,
        HarmonicMeanObjective,
    )
}


def build_selection_objective(name: str) -> SelectionObjective:
    try:
        return _REGISTRY[name]()
    except KeyError:
        raise UnknownSelectionObjective(name, list(_REGISTRY)) from None


def list_selection_objectives() -> list[str]:
    return sorted(_REGISTRY)


def row_input(inp: ExplainInput, b: int) -> ExplainInput:
    """Single-row ``[1, ...]`` view of a batch ExplainInput."""
    sl = slice(b, b + 1)
    return dc_replace(
        inp,
        items_to_explain=inp.items_to_explain[sl],
        user_ids=inp.user_ids[sl],
        input_ids=None if inp.input_ids is None else inp.input_ids[sl],
        attention_mask=None if inp.attention_mask is None else inp.attention_mask[sl],
        history=None if inp.history is None else inp.history[sl],
        attributable_mask=(
            None if inp.attributable_mask is None else inp.attributable_mask[sl]
        ),
    )


def tile_input(inp: ExplainInput, n: int) -> ExplainInput:
    """Tile a B=1 ExplainInput to B=n (attributable_mask included)."""

    def rep(t: torch.Tensor | None, dims: int) -> torch.Tensor | None:
        if t is None:
            return None
        return t.expand(n, *t.shape[1:]).contiguous() if dims > 1 else t.expand(n).contiguous()

    return dc_replace(
        inp,
        items_to_explain=rep(inp.items_to_explain, 1),
        user_ids=rep(inp.user_ids, 1),
        input_ids=rep(inp.input_ids, 2),
        attention_mask=rep(inp.attention_mask, 2),
        history=rep(inp.history, 2),
        attributable_mask=rep(inp.attributable_mask, 2),
    )


class CandidateAuditor:
    """Scores candidate explanations through the evaluator's own probe path.

    Both probes use the grading pipeline exactly: the evaluator's
    Truncate/Retain perturbations, ``full_sort_predict``, and the
    ``cdcg_ke`` PAD-only, strict-rank convention (no extra masking of the
    original history for HISTORY_VECTOR) — so the audition objective equals
    the metric that later grades the chosen explanation.

    Probes call the recommender directly, never the evaluator's counted
    ``_predict`` (the per-batch call invariant must not see them).
    """

    def __init__(
        self, recommender: BaseRecommender, objective: SelectionObjective
    ) -> None:
        self.recommender = (
            recommender.module if hasattr(recommender, "module") else recommender
        )
        self.objective = objective
        self._truncate = TruncatePerturbation(self.recommender)
        self._retain = RetainPerturbation(self.recommender)

    @torch.no_grad()
    def cdcg_probes(
        self, inp: ExplainInput, importance: torch.Tensor, ke: int
    ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        """CDCG of the target after truncating / retaining each row's top-``ke``.

        Args:
            inp: Batch input; each row is scored independently.
            importance: ``[B, L]`` / ``[B, V+1]`` per-row candidate scores.
            ke: Number of top positions the perturbations act on.

        Returns:
            ``(cdcg_trunc, cdcg_retain)``, each ``[B]`` or ``None`` when the
            objective does not need that probe.
        """
        attrs = Attributions(importance=importance)
        ct = self._probe(inp, self._truncate, attrs, ke) if self.objective.needs_truncate else None
        cr = self._probe(inp, self._retain, attrs, ke) if self.objective.needs_retain else None
        return ct, cr

    def _probe(
        self,
        inp: ExplainInput,
        perturbation: TruncatePerturbation | RetainPerturbation,
        attrs: Attributions,
        ke: int,
    ) -> torch.Tensor:
        perturbed = perturbation.apply(inp, attrs, ke)
        scores, _ = self.recommender.full_sort_predict(perturbed.to_recommender_batch())
        return self._cdcg(inp, scores)

    def _cdcg(self, inp: ExplainInput, scores: torch.Tensor) -> torch.Tensor:
        scores = scores.clone()
        scores[:, PAD_IDX] = float("-inf")
        targets = inp.items_to_explain.to(scores.device)
        target_scores = scores.gather(1, targets.view(-1, 1))
        dtype = torch.float32 if scores.device.type == "mps" else torch.float64
        ranks = (scores > target_scores).sum(dim=1).to(dtype) + 1.0
        return 1.0 / torch.log2(ranks + 1.0)

    @torch.no_grad()
    def select(
        self, inp: ExplainInput, candidates: List[torch.Tensor], ke: int
    ) -> torch.Tensor:
        """Per-user best candidate under the objective (first wins ties).

        Returns:
            The winning importance tensor, same shape as each candidate.
        """
        if len(candidates) == 1:
            return candidates[0]
        first = candidates[0]
        dtype = torch.float32 if first.device.type == "mps" else torch.float64
        best_val = torch.full(
            (inp.batch_size,), float("-inf"), dtype=dtype, device=first.device
        )
        best = first
        for cand in candidates:
            ct, cr = self.cdcg_probes(inp, cand, ke)
            val = self.objective.score(ct, cr).to(device=best_val.device, dtype=dtype)
            better = val > best_val
            best_val = torch.where(better, val, best_val)
            best = torch.where(better.unsqueeze(1).expand_as(cand), cand, best)
        return best


SelectionObjectiveBuilder: TypeAlias = Callable[[], SelectionObjective]

__all__ = [
    "CandidateAuditor",
    "DeletionObjective",
    "HarmonicMeanObjective",
    "InsertionObjective",
    "SelectionObjective",
    "UnknownSelectionObjective",
    "build_selection_objective",
    "list_selection_objectives",
    "row_input",
    "tile_input",
]
