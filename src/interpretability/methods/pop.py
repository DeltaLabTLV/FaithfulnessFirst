from __future__ import annotations

import itertools

import numpy as np
import torch
from torch.utils.data import DataLoader

from src.capabilities import Family
from src.interpretability.base import BaseExplainer
from src.interpretability.inputs import Attributions, ExplainInput
from src.interpretability.registry import register_explainer
from src.recommenders.base import BaseRecommender


class PopExplainer(BaseExplainer):
    """Popularity baseline: history items ranked by global item popularity.

    Importance of item i = its global interaction count in the training
    split; positions outside the user's history receive ``-inf``. Counts
    are computed once at construction from ``data_loader.dataset`` — the
    raw per-user item lists, *not* collated batches — so the result is
    identical for both families and unaffected by training-time collates
    (e.g. BERT4Rec's MLM masking).
    """

    name = "pop"
    supported_families = frozenset({Family.SEQUENTIAL, Family.HISTORY_VECTOR})
    is_dynamic = False
    requires_training = False

    def __init__(
        self,
        recommender: BaseRecommender,
        *,
        device: torch.device | str = "cpu",
        data_loader: DataLoader,
    ) -> None:
        """Count item popularity from the loader's underlying dataset.

        Args:
            recommender: Frozen recommender under explanation.
            device: Device for the popularity vector.
            data_loader: Train-split loader whose ``.dataset`` exposes
                ``item_lists`` (:class:`SequenceDataset` /
                :class:`MultiHotDataset`). Never iterated — only the raw
                item lists are read.
        """
        super().__init__(recommender, device=device)
        self._pop = self._count_items(data_loader.dataset).to(self.device)

    def _count_items(self, dataset) -> torch.Tensor:
        """Bincount item ids over all users' histories.

        Returns:
            Float tensor ``[num_items + 2]`` of interaction counts indexed
            by item id. Sized to cover PAD (0) and BERT4Rec's ``[MASK]``
            token (``num_items + 1``), both with count 0, so a gather over
            any token id is in-bounds.
        """
        item_lists: list[list[int]] = dataset.item_lists
        flat = np.fromiter(itertools.chain.from_iterable(item_lists), dtype=np.int64)
        counts = np.bincount(flat, minlength=self.recommender.num_items + 2)
        return torch.from_numpy(counts).float()

    def explain(self, inp: ExplainInput, *, ke: int | None = None) -> Attributions:
        """Score each history position by its item's global popularity.

        Ties (equal counts) get identical scores and are broken downstream
        by ``torch.topk`` — in practice lowest index first: oldest position
        for SEQUENTIAL, lowest item id for HISTORY_VECTOR.
        """
        pop = self._pop.to(inp.explainable_mask.device)
        if inp.family is Family.SEQUENTIAL:
            assert inp.input_ids is not None
            importance = pop[inp.input_ids]  # [B, L] gather by token id
        else:
            assert inp.history is not None
            importance = pop[: inp.history.size(1)].expand(inp.history.size(0), -1)
        importance = importance.masked_fill(~inp.explainable_mask, float("-inf"))
        return Attributions(importance=importance)


@register_explainer("pop")
def _build_pop(
    recommender: BaseRecommender, params: dict, device: torch.device
) -> PopExplainer:
    data_loader = params.get("data_loader")
    if data_loader is None:
        raise ValueError(
            "pop requires a train data_loader (injected by run_explainer_eval.py)"
        )
    return PopExplainer(recommender, device=device, data_loader=data_loader)
