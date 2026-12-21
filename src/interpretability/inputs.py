from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Any

import torch

from src.capabilities import Family


@dataclass(frozen=True)
class ExplainInput:
    """One uniform input contract for both recommender families.

    A tagged union keyed on :attr:`family`: the SEQUENTIAL branch carries
    ``input_ids`` + ``attention_mask``; the HISTORY_VECTOR branch carries
    ``history``. Both branches always carry ``user_ids`` and
    ``items_to_explain`` (the recommendation whose support we attribute).
    ``__post_init__`` enforces that the fields required by the chosen
    family are present.

    The evaluator builds one ``ExplainInput`` per batch and feeds the same
    frozen object to every active explainer, so the cache key
    (``user_ids``) is stable across explainers. Perturbations derive new
    inputs via :meth:`replace_sequential` / :meth:`replace_history` rather
    than mutating in place.

    Attributes:
        family: Recommender family the input is shaped for. Selects which
            of the optional fields below must be populated.
        items_to_explain: ``[B]`` long tensor of item ids — vocab indices
            in the recommender's item space, not ranks — whose
            recommendation we are attributing. Resolved upstream by the
            evaluator from the recommender's original scores (the item at a
            given top-k rank per row).
        user_ids: ``[B]`` long tensor; the cache key for static explainers,
            so an attribution is computed at most once per user.
        input_ids: SEQUENTIAL only — ``[B, L]`` token sequence.
        attention_mask: SEQUENTIAL only — ``[B, L]``, 1=valid, 0=PAD.
        history: HISTORY_VECTOR only — ``[B, num_items+1]`` multi-hot
            interaction vector.
        attributable_mask: SEQUENTIAL only, optional — ``[B, L]`` override
            for :attr:`explainable_mask`. The evaluator supplies it when an
            attended position is *not* an attributable history item — chiefly
            BERT4Rec's trailing ``[MASK]`` query token, which carries
            ``attention_mask == 1`` but must never be attributed or perturbed.
            ``None`` ⇒ every non-PAD position is attributable.
    """

    family: Family
    items_to_explain: torch.Tensor
    user_ids: torch.Tensor
    input_ids: torch.Tensor | None = None
    attention_mask: torch.Tensor | None = None
    history: torch.Tensor | None = None
    attributable_mask: torch.Tensor | None = None

    def __post_init__(self) -> None:
        if self.family is Family.SEQUENTIAL:
            if self.input_ids is None or self.attention_mask is None:
                raise ValueError(
                    "SEQUENTIAL ExplainInput requires input_ids and attention_mask"
                )
        elif self.family is Family.HISTORY_VECTOR:
            if self.history is None:
                raise ValueError("HISTORY_VECTOR ExplainInput requires history")

    @property
    def batch_size(self) -> int:
        return int(self.user_ids.shape[0])

    @property
    def explainable_mask(self) -> torch.Tensor:
        """Bool ``[B, L]`` / ``[B, num_items+1]`` of attributable positions.

        The single source of truth for "which positions an explainer may
        score and a perturbation may touch". SEQUENTIAL: non-PAD positions,
        minus any query token the evaluator excluded via
        ``attributable_mask`` (e.g. BERT4Rec's trailing ``[MASK]``).
        HISTORY_VECTOR: positions the user actually interacted with
        (``history > 0``).

        Explainers should ``masked_fill(~explainable_mask, -inf)`` so the
        perturbation top-k can never select a non-candidate; the
        perturbation also consults this mask defensively.
        """
        if self.attributable_mask is not None:
            return self.attributable_mask.bool()
        if self.family is Family.SEQUENTIAL:
            assert self.attention_mask is not None
            return self.attention_mask != 0
        assert self.history is not None
        return self.history > 0

    @classmethod
    def from_batch(
        cls,
        batch: dict[str, torch.Tensor],
        *,
        family: Family,
        items_to_explain: torch.Tensor,
        attributable_mask: torch.Tensor | None = None,
    ) -> ExplainInput:
        """Adapt a dataloader batch into an ``ExplainInput`` for ``family``.

        The dataloader's family-specific keys (``inputs`` / ``attention_mask``
        for sequential; ``history`` for HV) are mapped to the union's slots.
        ``items_to_explain`` is resolved by the caller (the evaluator) — the
        recommendation we want to explain is a function of the recommender's
        original scores, not the dataloader batch. ``attributable_mask``
        (SEQUENTIAL only) lets the caller exclude attended-but-non-attributable
        query tokens (BERT4Rec's ``[MASK]``); ignored for HISTORY_VECTOR.
        """
        user_ids = batch["user_id"]
        if family is Family.SEQUENTIAL:
            return cls(
                family=family,
                items_to_explain=items_to_explain,
                user_ids=user_ids,
                input_ids=batch["inputs"],
                attention_mask=batch["attention_mask"],
                attributable_mask=attributable_mask,
            )
        return cls(
            family=family,
            items_to_explain=items_to_explain,
            user_ids=user_ids,
            history=batch["history"],
        )

    def replace_sequential(
        self, *, input_ids: torch.Tensor, attention_mask: torch.Tensor
    ) -> ExplainInput:
        """Return a new SEQUENTIAL input with perturbed tokens / mask."""
        if self.family is not Family.SEQUENTIAL:
            raise ValueError("replace_sequential is SEQUENTIAL-only")
        return replace(self, input_ids=input_ids, attention_mask=attention_mask)

    def replace_history(self, *, history: torch.Tensor) -> ExplainInput:
        """Return a new HISTORY_VECTOR input with a perturbed history."""
        if self.family is not Family.HISTORY_VECTOR:
            raise ValueError("replace_history is HISTORY_VECTOR-only")
        return replace(self, history=history)

    def to_recommender_batch(self) -> dict[str, torch.Tensor]:
        """Convert back to the dict shape that ``full_sort_predict`` consumes.

        ``labels`` is set to ``items_to_explain`` so that downstream call
        sites that expect a ``(scores, labels)`` shape from
        ``full_sort_predict`` get a consistent label vector. Fidelity
        metrics do not consume ``labels`` (they consume
        ``items_to_explain`` directly), so this is a convenience.
        """
        if self.family is Family.SEQUENTIAL:
            return {
                "user_id": self.user_ids,
                "inputs": self.input_ids,  # type: ignore[dict-item]
                "attention_mask": self.attention_mask,  # type: ignore[dict-item]
                "labels": self.items_to_explain,
            }
        return {
            "user_id": self.user_ids,
            "history": self.history,  # type: ignore[dict-item]
            "target": self.items_to_explain,
        }


@dataclass(frozen=True)
class Attributions:
    """Per-position importance scores produced by an explainer.

    Attributes:
        importance: SEQUENTIAL ``[B, L]`` or HISTORY_VECTOR
            ``[B, num_items+1]``. Larger = more important. PAD / inactive
            positions must be ``-inf`` (or ``0`` if the explainer's
            semantics allow) so the perturbation top-k can never select
            them.
        aux: Optional auxiliary tensors a concrete explainer may want to
            keep around for downstream consumers — gradients, baselines,
            soft masks, etc. Evaluator and metrics ignore ``aux``;
            learned-explainer trainers may inspect it.
    """

    importance: torch.Tensor
    aux: dict[str, Any] = field(default_factory=dict)


__all__ = ["Attributions", "ExplainInput"]
