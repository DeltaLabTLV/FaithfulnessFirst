from __future__ import annotations

import torch
from torch.nn.utils.rnn import pad_sequence

PAD_IDX = 0

# todo-cancel out tokenizer and move logic to collates ? (now that preproccessing handles label encoding)
class SequenceTokenizer:
    """Sequence tokenizer for sequential recommenders.

    Items are already integer-encoded by the preprocessing pipeline
    (LabelEncoder puts items at ids 1..num_items, leaving 0 for PAD).
    This tokenizer therefore does **not** re-map items; it only adds the
    BERT4Rec [MASK] token (if applicable) and provides batching utilities
    (left-truncate, left-pad).

    Stateless-ish utility (just three integers of state). The configured
    max_seq_length defines the model's input width.

    Vocabulary layout:

    * 0 — PAD (always)
    * 1 ... num_items — item ids (set by the LabelEncoder)
    * num_items + 1 — [MASK] (only when has_mask_token=True)

    Left-padding + left-truncation match LXSR's convention: the model
    always sees the most recent items on the right and a causal mask
    (SASRec) or bidirectional context (BERT4Rec) attends over the valid
    prefix.
    """

    def __init__(
        self,
        *,
        num_items: int,
        max_seq_length: int,
        has_mask_token: bool = False,
    ) -> None:
        self.num_items = num_items
        self.max_seq_length = max_seq_length
        self.has_mask_token = has_mask_token

    @property
    def padding_idx(self) -> int:
        return PAD_IDX

    @property
    def mask_idx(self) -> int | None:
        """num_items + 1 if MASK is configured (BERT4Rec); else None."""
        return self.num_items + 1 if self.has_mask_token else None

    @property
    def vocab_size(self) -> int:
        """Total token count = num_items + PAD ( + MASK)."""
        return self.num_items + 1 + (1 if self.has_mask_token else 0)

    def __call__(
        self,
        sequences: list[list[int]],
        *,
        pad: str = "dynamic_padding",
    ) -> dict[str, torch.Tensor]:
        """Tokenize a batch of integer-id sequences.

        Args:
            sequences: One list[int] per sample. Item ids are already in
                1..num_items (PAD=0); we left-truncate to max_seq_length
                and left-pad to a common length.
            pad: "dynamic_padding" pads to the longest sequence in the
                batch (capped at max_seq_length); "max_length" pads to
                max_seq_length exactly.

        Returns:
            {"input_ids": LongTensor[B, L], "attention_mask": LongTensor[B, L]}
            where attention_mask is 1 for real tokens and 0 for PAD.
        """
        if pad not in {"dynamic_padding", "max_length"}:
            raise ValueError(f"unknown pad mode: {pad!r}")

        truncated = [
            seq[-self.max_seq_length :] if len(seq) > self.max_seq_length else seq
            for seq in sequences
        ]
        if pad == "max_length":
            target_len = self.max_seq_length
        else:
            target_len = min(max(len(s) for s in truncated), self.max_seq_length)

        input_tensors = [torch.tensor(s, dtype=torch.long) for s in truncated]
        mask_tensors = [torch.ones(len(s), dtype=torch.long) for s in truncated]
        padded_inputs = pad_sequence(
            input_tensors, batch_first=True, padding_value=PAD_IDX, padding_side="left"
        )
        padded_masks = pad_sequence(
            mask_tensors, batch_first=True, padding_value=0, padding_side="left"
        )
        # Force exact width when pad=max_length and the batch is shorter.
        if padded_inputs.size(1) < target_len:
            pad_extra = target_len - padded_inputs.size(1)
            padded_inputs = torch.nn.functional.pad(padded_inputs, (pad_extra, 0), value=PAD_IDX)
            padded_masks = torch.nn.functional.pad(padded_masks, (pad_extra, 0), value=0)
        elif padded_inputs.size(1) > target_len:
            padded_inputs = padded_inputs[:, -target_len:]
            padded_masks = padded_masks[:, -target_len:]
        return {"input_ids": padded_inputs, "attention_mask": padded_masks}

__all__ = ["PAD_IDX", "SequenceTokenizer"]
