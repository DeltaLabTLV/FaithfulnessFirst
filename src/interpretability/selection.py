from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import replace as dc_replace
from typing import Callable, ClassVar, List, TypeAlias

import torch

from src.capabilities import Family
from src.datasets.tokenizer import PAD_IDX
from src.interpretability.fidelity.perturbations import (
    RetainPerturbation,
    TruncatePerturbation,
)
from src.interpretability.fidelity.metric import target_probability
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
        readout: Which quantity the probe returns -- ``"cdcg"`` (the target's
            rank, what cdcg_ke/ins_cdcg_ke grade) or ``"prob"`` (the target's
            probability, what del_ke grades). Same perturbation either way.
    """

    name: ClassVar[str]
    needs_truncate: ClassVar[bool]
    needs_retain: ClassVar[bool]
    readout: ClassVar[str] = "cdcg"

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


class DelKeObjective(SelectionObjective):
    """Necessity measured the way del_ke grades it: the target's probability.

    Same TRUNCATE probe as ``del``, different readout. ``del`` scores the
    target's RANK (competitive -- it improves when rivals rise); del_ke scores
    the target's PROBABILITY (absolute). Measured over the 9 HV cells the two
    rank explainers at only rho ~ +0.50, and PLS sits 1st-3rd on cdcg_ke while
    7th-14th on del_ke, so optimising one does not optimise the other.

    The graded metric is p(perturbed)/p(original), but the denominator is
    constant across candidates for a row, so it cancels in the argmax. Only
    the perturbed probability is needed: no extra forward pass, and
    ``probes_per_candidate`` stays 1 -- the iso-budget formulas are unchanged.
    """

    name = "del_ke"
    needs_truncate = True
    needs_retain = False
    readout = "prob"

    def score(self, cdcg_trunc, cdcg_retain):
        return -cdcg_trunc          # holds the probability under readout="prob"


class InsKeObjective(SelectionObjective):
    """Sufficiency measured the way ins_ke grades it: the target's probability.

    Same RETAIN probe as ``ins``, different readout. ``ins`` scores the
    target's RANK on the retained-only input (competitive -- it degrades when
    rivals also survive the retention); ins_ke scores the target's
    PROBABILITY there (absolute -- how much of the model's original
    confidence the kept subset restores on its own). The same rank-vs-
    probability divergence that separates ``del`` from del_ke applies here.

    The graded metric is p(retained)/p(original) (``metrics/ins_ke.py``), but
    the denominator is constant across candidates for a row, so it cancels in
    the argmax. Only the retained probability is needed: no extra forward
    pass, and ``probes_per_candidate`` stays 1 -- the iso-budget formulas are
    unchanged.

    The readout is dispatched per objective, not per probe
    (``CandidateAuditor._probe``), so the RETAIN probe returns the probability
    here exactly as the TRUNCATE probe does for del_ke, after the same
    unconditional original-history re-mask the evaluator applies to every
    mode.
    """

    name = "ins_ke"
    needs_truncate = False
    needs_retain = True
    readout = "prob"

    def score(self, cdcg_trunc, cdcg_retain):
        # Holds the probability under readout="prob"; unnegated like ``ins``,
        # because higher retained probability = more sufficient = better.
        return cdcg_retain


_REGISTRY: dict[str, type[SelectionObjective]] = {
    cls.name: cls
    for cls in (
        DeletionObjective,
        InsertionObjective,
        HarmonicMeanObjective,
        DelKeObjective,
        InsKeObjective,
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
    Truncate/Retain perturbations, ``full_sort_predict``, and (HISTORY_VECTOR)
    the evaluator's original-history re-mask — items the perturbation removed
    must not re-enter the ranking — applied unconditionally in ``_probe``
    before either readout, so both the rank (``cdcg``) and probability
    (``prob``) readouts see exactly what the evaluator grades. The mask
    always reshapes the ``cdcg`` ranking; for ``prob`` it is a no-op under a
    sigmoid recommender (the target is never a history item, so its own
    column is never masked) and a denominator shift under a softmax one —
    in both cases exactly what the evaluator's del_ke/ins_ke already grade.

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
        # Original-history re-mask, unconditional for HISTORY_VECTOR, applied
        # BEFORE the readout dispatch so it covers both probes exactly like
        # the evaluator's own (equally unconditional) re-mask -- moved up
        # from _cdcg, which used to be the only readout that got it.
        if inp.family is Family.HISTORY_VECTOR:
            assert inp.history is not None
            scores = scores.masked_fill(
                inp.history.to(scores.device).bool(), float("-inf")
            )
        if self.objective.readout == "prob":
            return self._target_prob(inp, scores)
        return self._cdcg(inp, scores)

    def _target_prob(self, inp: ExplainInput, scores: torch.Tensor) -> torch.Tensor:
        """Target probability, matching del_ke's grading exactly.

        Deliberately does NOT mask PAD: metrics/del_ke.py squashes the raw
        scores, so under softmax the PAD column sits inside the denominator
        there too. Masking it here would make the auditor disagree with the
        grader -- the very defect this objective is meant to avoid.
        """
        return target_probability(
            scores,
            inp.items_to_explain.to(scores.device),
            self.recommender.score_activation,
        )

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
    "DelKeObjective",
    "DeletionObjective",
    "HarmonicMeanObjective",
    "InsKeObjective",
    "InsertionObjective",
    "SelectionObjective",
    "UnknownSelectionObjective",
    "build_selection_objective",
    "list_selection_objectives",
    "row_input",
    "tile_input",
]
