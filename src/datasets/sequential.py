from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd
import torch
import torch.nn.functional as F
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset

from src.datasets.tokenizer import SequenceTokenizer


class SequenceDataset(Dataset):
    """One sample per user: their full ordered item history.

    Reads the preprocessed CSV (user_id, item_id, timestamp[, rating])
    and groups by user, sorted by time. Each __getitem__ returns the user's items + their timestamps so eval-
    time collates can apply the time_threshold masking.
    """

    USER_COL = "user_id"
    ITEM_COL = "item_id"
    TIMESTAMP_COL = "timestamp"

    def __init__(
        self,
        csv_path: Path,
        warm_items: set[int] | None = None,
        drop_cold_users: bool = False,
    ) -> None:
        """Load and group a preprocessed split.

        Args:
            csv_path: Preprocessed CSV (user_id, item_id, timestamp[, rating]).
            warm_items: Items the model can actually learn (its training
                corpus). Items are label-encoded over the FULL catalog before
                splitting, so an item first seen after the cutoff still has a
                valid id and an embedding row — it simply never received
                gradient. It is therefore unrecallable as a target and injects
                an untrained embedding as context. When given, cold
                interactions are removed.
            drop_cold_users: How to remove them. Default ``False`` drops only
                the cold *interactions*, keeping every user. ``True`` ,discards the whole sequence.
        """
        df = pd.read_csv(csv_path)
        if self.TIMESTAMP_COL not in df.columns:
            raise ValueError(
                f"sequential dataset requires {self.TIMESTAMP_COL!r} column; "
                f"got {list(df.columns)}"
            )
        self.total_users = int(df[self.USER_COL].nunique())
        self.dropped_users = 0
        self.dropped_rows = 0
        if warm_items is not None:
            before = len(df)
            if drop_cold_users:
                cold_users = df.loc[~df[self.ITEM_COL].isin(warm_items), self.USER_COL].unique()
                df = df[~df[self.USER_COL].isin(cold_users)]
            else:
                df = df[df[self.ITEM_COL].isin(warm_items)]
                # A user needs >= 2 interactions to yield an input/target pair.
                df = df[df.groupby(self.USER_COL)[self.ITEM_COL].transform("size") >= 2]
            self.dropped_rows = before - len(df)
            self.dropped_users = self.total_users - int(df[self.USER_COL].nunique())
            if df.empty:
                raise ValueError(
                    f"warm-item filtering removed every interaction from {csv_path}"
                )
        df = df.sort_values([self.USER_COL, self.TIMESTAMP_COL], kind="stable")
        grouped = (
            df.groupby(self.USER_COL, sort=True)
            .agg({self.ITEM_COL: list, self.TIMESTAMP_COL: list})
            .reset_index()
        )
        self._users: list[int] = grouped[self.USER_COL].tolist()
        self._items: list[list[int]] = grouped[self.ITEM_COL].tolist()
        self._times: list[list[int]] = grouped[self.TIMESTAMP_COL].tolist()

    def __len__(self) -> int:
        return len(self._users)

    @property
    def item_lists(self) -> list[list[int]]:
        """Per-user raw item-id lists (ids in 1..num_items), pre-collate."""
        return self._items

    def __getitem__(self, idx: int) -> dict[str, Any]:
        return {
            "user_id": self._users[idx],
            "items": self._items[idx],
            "times": self._times[idx],
        }

def load_inference_threshold(thresholds_path: Path, *, key: str = "time_threshold") -> float | None:
    """Read time_threshold (or val_time_threshold) from the JSON
    sidecar produced by the preprocessing pipeline."""
    payload = json.loads(thresholds_path.read_text())
    return payload.get(key)



# Collates for dataloaders sequential datasets.

def next_item_collate_fn(
    batch: list[dict[str, Any]],
    tokenizer: SequenceTokenizer,
    inference_threshold: float | None = None,
) -> dict[str, torch.Tensor]:
    """Next-item-prediction collate for SASRec / GRU4Rec.

    Inputs = seq[:-1], labels = seq[1:] (shifted by one). PAD positions
    in labels become -100. When inference_threshold is set, labels whose
    item-timestamp is <= threshold are *also* masked to -100 — the model
    is exposed to the full sequence but the loss / metric only counts the
    post-threshold future (LXSR pattern).
    """
    raw_items = [item["items"] for item in batch]
    raw_times = [item["times"] for item in batch]

    inputs_tok = tokenizer([seq[:-1] for seq in raw_items], pad="dynamic_padding")
    labels_tok = tokenizer([seq[1:] for seq in raw_items], pad="dynamic_padding")
    labels = labels_tok["input_ids"].clone()
    # PAD → -100 (CrossEntropy ignore_index).
    labels[labels == tokenizer.padding_idx] = -100

    if inference_threshold is not None:
        # Build a [B, L] tensor of label timestamps aligned to the labels tensor,
        # mirroring the tokenizer's left-truncate + left-pad rule.
        max_len = tokenizer.max_seq_length
        times_seqs = [
            torch.tensor(t[1:][-max_len:], dtype=torch.float32) for t in raw_times
        ]
        label_times = pad_sequence(
            times_seqs, batch_first=True, padding_value=0.0, padding_side="left"
        )
        if label_times.size(1) < labels.size(1):
            label_times = F.pad(label_times, (labels.size(1) - label_times.size(1), 0))
        labels = torch.where(label_times <= inference_threshold, torch.full_like(labels, -100), labels)

    return {
        "user_id": torch.tensor([item["user_id"] for item in batch], dtype=torch.long),
        "inputs": inputs_tok["input_ids"],
        "attention_mask": inputs_tok["attention_mask"],
        "labels": labels,
    }


def mlm_collate_fn(
    batch: list[dict[str, Any]],
    tokenizer: SequenceTokenizer,
    inference_threshold: float | None = None,  # noqa: ARG001 (training-time collate)
    mlm_probability: float = 0.15,
) -> dict[str, torch.Tensor]:
    """BERT4Rec MLM training collate.

    For each token, with probability mlm_probability: 80% → [MASK],
    10% → random other token, 10% → keep original. Unmasked positions get
    labels -100 so only masked-position loss is counted.
    """
    if tokenizer.mask_idx is None:
        raise ValueError("mlm_collate_fn requires a tokenizer with has_mask_token=True")
    tok = tokenizer([item["items"] for item in batch], pad="dynamic_padding")
    inputs = tok["input_ids"].clone()
    labels = inputs.clone()

    prob = torch.full(labels.shape, mlm_probability)
    prob.masked_fill_(inputs.eq(tokenizer.padding_idx), 0.0)
    masked_positions = torch.bernoulli(prob).bool()
    labels[~masked_positions] = -100

    # 80% replace with [MASK]; 10% replace with random token; 10% keep.
    replace_mask = torch.bernoulli(torch.full(labels.shape, 0.8)).bool() & masked_positions
    inputs[replace_mask] = tokenizer.mask_idx
    replace_random = (
        torch.bernoulli(torch.full(labels.shape, 0.5)).bool()
        & masked_positions
        & ~replace_mask
    )
    random_tokens = torch.randint(0, tokenizer.vocab_size, labels.shape, dtype=torch.long)
    inputs[replace_random] = random_tokens[replace_random]

    return {
        "user_id": torch.tensor([item["user_id"] for item in batch], dtype=torch.long),
        "inputs": inputs,
        "attention_mask": tok["attention_mask"],
        "labels": labels,
    }


def leave_one_out_collate_fn(
    batch: list[dict[str, Any]],
    tokenizer: SequenceTokenizer,
    inference_threshold: float | None = None,  # noqa: ARG001 (eval against single target)
) -> dict[str, torch.Tensor]:
    """Eval collate: last item per sequence is the target.

    SASRec / GRU4Rec: drop the last token from inputs; target = original
    last token. BERT4Rec: replace the last token with [MASK]; target
    = original last token.
    """
    raw_items = [item["items"] for item in batch]
    tok = tokenizer(raw_items, pad="dynamic_padding")
    input_ids = tok["input_ids"].clone()
    attention_mask = tok["attention_mask"].clone()

    if (attention_mask.sum(dim=1) < 2).any():
        raise ValueError("some sequences are too short (< 2 items) for leave-one-out eval")

    labels = input_ids[:, -1].clone()
    if tokenizer.has_mask_token:
        # BERT4Rec: mask the final position; the model is asked to fill it.
        input_ids[:, -1] = tokenizer.mask_idx  # type: ignore[assignment]
    else:
        # SASRec / GRU4Rec: drop the last position from the model's input.
        input_ids = input_ids[:, :-1]
        attention_mask = attention_mask[:, :-1]

    return {
        "user_id": torch.tensor([item["user_id"] for item in batch], dtype=torch.long),
        "inputs": input_ids,
        "attention_mask": attention_mask,
        "labels": labels,
    }


__all__ = [
    "SequenceDataset",
    "next_item_collate_fn",
    "leave_one_out_collate_fn",
    "load_inference_threshold",
    "mlm_collate_fn",
]
