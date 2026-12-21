from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.capabilities import Capability, Family
from src.recommenders.base import BaseRecommender


class BaseSequentialRecommender(BaseRecommender):
    """Family base for sequential recommenders.

    Pins family to SEQUENTIAL and defines the shape contract:
    forward(input_ids [B, L], attention_mask [B, L]) -> logits [B, L, V].
    forward is not abstract here — concrete subclasses
    (BaseTransformerRecommender, GRU4Rec) implement it differently.

    Provides default calculate_loss (CE with label smoothing, ignore_index=-100,
    next-item prediction at every position) and default full_sort_predict that auto-dispatches:

    - labels [B, L]: successive eval, keep positions where label != -100,
      returns scores [N, V], labels [N]. Default for gpt-style training.
    - labels [B]:  leave-one-out, gather the last non-PAD position,
      returns scores [B, V], labels [B]. Used by BERT4Rec eval and
      leave_one_out_collate_fn.
    """

    family = Family.SEQUENTIAL
    score_activation = "softmax"

    DEFAULT_LABEL_SMOOTHING = 0.1

    def __init__(self, num_items: int, *, label_smoothing: float = DEFAULT_LABEL_SMOOTHING) -> None:
        super().__init__(num_items=num_items)
        self.label_smoothing = label_smoothing

    @property
    def vocab_size(self) -> int:
        """num_items + PAD (+ MASK when HAS_MASK_TOKEN). Single source of truth."""
        return self.num_items + 1 + (1 if Capability.HAS_MASK_TOKEN in self.capabilities else 0)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        """input_ids [B, L] + attention_mask [B, L] -> logits [B, L, V]."""
        raise NotImplementedError

    @staticmethod
    def gather_last_hidden(
        logits: torch.Tensor, attention_mask: torch.Tensor
    ) -> torch.Tensor:
        """Extract the last non-PAD position's logits per row.

        Works for both left- and right-padding by reading the mask.
        """
        last_pos = attention_mask.size(1) - 1 - attention_mask.flip(1).argmax(dim=1)
        batch_idx = torch.arange(logits.size(0), device=logits.device)
        return logits[batch_idx, last_pos]

    def calculate_loss(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        logits = self(batch["inputs"], batch["attention_mask"])
        return F.cross_entropy(
            logits.view(-1, logits.size(-1)),
            batch["labels"].view(-1),
            ignore_index=-100,
            label_smoothing=self.label_smoothing,
        )

    def full_sort_predict(
        self, batch: dict[str, torch.Tensor]
    ) -> tuple[torch.Tensor, torch.Tensor]:
        logits = self(batch["inputs"], batch["attention_mask"])
        labels = batch["labels"]
        if labels.dim() == 1:
            return self.gather_last_hidden(logits, batch["attention_mask"]), labels
        flat_logits = logits.view(-1, logits.size(-1))
        flat_labels = labels.view(-1)
        valid = flat_labels != -100
        return flat_logits[valid], flat_labels[valid]


__all__ = ["BaseSequentialRecommender"]
