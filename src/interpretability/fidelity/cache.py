from __future__ import annotations

from collections.abc import Iterable

import torch

from src.interpretability.fidelity.metric import PerturbationMode
from src.interpretability.inputs import Attributions


class AttributionCache:
    """Stores explainer attributions so the evaluator never recomputes them.

    The evaluator processes one batch of users at a time and clears this
    cache between batches. Within a batch it caches attributions so each
    explainer runs only once. Two cases:

    - Static explainers (``is_dynamic=False``): one attribution serves
      every explanation budget ``ke``, so the entry is keyed by explainer
      name alone.
    - Dynamic explainers (``is_dynamic=True``): the attribution changes
      with ``ke``, so the entry is keyed by ``(explainer, ke)``.

    Neither cache keys by ``user_id``: an explainer scores all users in
    the batch in one pass, so no user is ever computed twice.

    The opt-in persistent buffer (``persist_attributions=True``) is the
    one exception that does key by ``user_id`` — but only to export every
    user's scores at the end, not to skip work. It keeps per-user rows
    keyed by ``(explainer, item_rank, user_id)``, survives :meth:`clear`,
    and is read at end-of-eval by :func:`write_attributions_npz`. See
    :meth:`record_persistent`.
    """

    def __init__(self, *, persist_attributions: bool = False) -> None:
        """Construct the per-batch cache.

        Args:
            persist_attributions: When ``True``, the cache additionally
                accumulates a separate per-user buffer keyed by
                ``(explainer, item_rank, user_id)`` that survives
                :meth:`clear` and is consumed at end-of-eval by
                :func:`write_attributions_npz`. Default ``False`` —
                opt-in because the buffer can grow to hundreds of MB on
                history-vector datasets (one ``[num_items+1]`` row per
                test user per explainer).
        """
        # explainer -> Attributions([B, ...]); one batch-wide entry per explainer.
        self._static: dict[str, Attributions] = {}
        # (explainer, ke) -> Attributions([B, ...]); one entry per budget.
        self._dynamic: dict[tuple[str, int], Attributions] = {}
        self._persist_attributions = persist_attributions
        # Persistent buffer: (explainer, item_rank) -> {user_id -> importance row}.
        # The leaf tensor is detached + on CPU so DDP gather is cheap.
        self._persistent: dict[tuple[str, int], dict[int, torch.Tensor]] = {}

    def put_static(self, explainer: str, attrs: Attributions) -> None:
        """Cache a static explainer's batch attribution (shared across all ``ke``)."""
        self._static[explainer] = attrs

    def get_static(self, explainer: str) -> Attributions | None:
        """Return the cached static attribution, or ``None`` on a miss."""
        return self._static.get(explainer)

    def put_dynamic(self, explainer: str, ke: int, attrs: Attributions) -> None:
        """Cache a dynamic explainer's attribution for one explanation budget ``ke``."""
        self._dynamic[(explainer, ke)] = attrs

    def get_dynamic(self, explainer: str, ke: int) -> Attributions | None:
        """Return the cached attribution for this ``(explainer, ke)``, or ``None``."""
        return self._dynamic.get((explainer, ke))

    def clear(self) -> None:
        """Drop per-batch state. Persistent attributions (if enabled) survive."""
        self._static.clear()
        self._dynamic.clear()

    @property
    def persists_attributions(self) -> bool:
        """Whether the persistent export buffer is enabled."""
        return self._persist_attributions

    def record_persistent(
        self,
        *,
        explainer: str,
        item_rank: int,
        user_ids: torch.Tensor,
        importance: torch.Tensor,
    ) -> None:
        """Stash a batch's per-user importance rows into the persistent buffer.

        Called by the evaluator once per ``(batch, explainer, item_rank)``
        when ``persist_attributions=True``. Tensors are detached + moved
        to CPU on entry so the buffer is GPU-free (the rank-0 gather +
        dump path expects CPU tensors).

        Args:
            explainer: Registered explainer name.
            item_rank: Index of the recommendation being explained.
            user_ids: ``[B]`` long tensor of user ids.
            importance: ``[B, L_or_num_items+1]`` importance scores.
        """
        if not self._persist_attributions:
            return
        bucket = self._persistent.setdefault((explainer, item_rank), {})
        ids = user_ids.detach().cpu().tolist()
        rows = importance.detach().to(torch.float32).cpu()
        for i, uid in enumerate(ids):
            # If the same user appears in two batches (shouldn't with
            # DistributedSampler(shuffle=False)), the later write wins —
            # both are equally valid for an unchanged input.
            bucket[int(uid)] = rows[i].clone()  # a view would pickle its whole [B, W] batch in gather_object

    def persistent_groups(self) -> list[tuple[str, int]]:
        """List ``(explainer, item_rank)`` keys with stored attributions."""
        return list(self._persistent.keys())

    def persistent_payload(
        self, *, explainer: str, item_rank: int
    ) -> dict[int, torch.Tensor]:
        """Return the per-user importance map for one group."""
        return self._persistent.get((explainer, item_rank), {})


class ScoreCache:
    """Per-batch cache of perturbed-recommender scores, keyed by ``(explainer, ke, mode)``.

    The key omits the metric on purpose: the perturbed scores depend only
    on which explainer was applied, the budget ``ke``, and the perturbation
    ``mode`` — not on which metric reads them. So the recommender's
    ``full_sort_predict`` runs once per ``(explainer, ke, mode)`` and every
    metric needing that triple reads the same cached tensor, instead of
    re-running the model per metric.

    Cleared at the top of each batch.
    """

    def __init__(self) -> None:
        # (explainer, ke, mode) -> recommender scores [B, num_items].
        self._scores: dict[tuple[str, int, PerturbationMode], torch.Tensor] = {}

    def put(
        self,
        *,
        explainer: str,
        ke: int,
        mode: PerturbationMode,
        scores: torch.Tensor,
    ) -> None:
        """Cache the recommender's scores for one ``(explainer, ke, mode)`` triple."""
        self._scores[(explainer, ke, mode)] = scores

    def get(
        self, *, explainer: str, ke: int, mode: PerturbationMode
    ) -> torch.Tensor:
        """Return cached scores for the triple. Raises ``KeyError`` on a miss.

        Call :meth:`has` first; a miss here means the evaluator skipped a
        required ``put`` and is a logic bug, not a recompute signal.
        """
        return self._scores[(explainer, ke, mode)]

    def has(self, *, explainer: str, ke: int, mode: PerturbationMode) -> bool:
        """Whether scores for this ``(explainer, ke, mode)`` triple are cached."""
        return (explainer, ke, mode) in self._scores

    def keys(self) -> Iterable[tuple[str, int, PerturbationMode]]:
        """Iterate every cached ``(explainer, ke, mode)`` triple."""
        return self._scores.keys()

    def clear(self) -> None:
        """Drop all cached scores. Called by the evaluator at the top of each batch."""
        self._scores.clear()


__all__ = ["AttributionCache", "ScoreCache"]
