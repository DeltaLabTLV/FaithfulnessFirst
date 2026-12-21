from __future__ import annotations

from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

USER_COL = "user_id"
ITEM_COL = "item_id"
TIMESTAMP_COL = "timestamp"


TargetMode = Literal["random", "last", "threshold", "full"]

#toDo - think about successive eval
class MultiHotDataset(Dataset):
    """One sample per user. Returns (history_multi_hot, target_item).

    The dataset stores per-user item lists (plus optional timestamps) once
    at construction and lazily materializes the multi-hot tensor on each __getitem__.

    Args:
        csv_path: Preprocessed CSV produced by :mod: src.preprocess.pipeline.
        num_items: Catalog size (so we know the multi-hot width). Read this from "meta.json" file.
        target_mode:
            - "random": drop one random item per user as the target (training).
            - "last": the user's last item (by time) is the target (eval, no temporal cutoff).
            - "threshold": items with timestamp > inference_threshold are targets
        inference_threshold: Required when target_mode == "threshold".
        seed: For "random" target sampling; deterministic when set.
    """

    def __init__(
        self,
        csv_path: Path,
        *,
        num_items: int,
        target_mode: TargetMode = "random",
        inference_threshold: float | None = None,
        seed: int = 42,
        warm_items: set[int] | None = None,
    ) -> None:
        """Group a preprocessed split into per-user histories.

        Args:
            csv_path: Preprocessed CSV (user_id, item_id[, timestamp]).
            num_items: Width of the multi-hot vector.
            target_mode: How the target item is chosen.
            inference_threshold: Required when ``target_mode='threshold'``.
            seed: RNG seed for ``target_mode='random'``.
            warm_items: Items the model can actually learn. When given, cold
                interactions are dropped before target selection, so both the
                multi-hot input and the target are warm. Cold items matter more
                here than for sequential models: the history vector *is* the
                whole input, so a cold entry flips a dimension whose first-layer
                weights are pure initialization noise. Users left with <2
                interactions are dropped (one is needed for input, one target).
        """
        if target_mode == "threshold" and inference_threshold is None:
            raise ValueError("target_mode='threshold' requires inference_threshold")
        self.num_items = num_items
        self.target_mode = target_mode
        self.inference_threshold = inference_threshold
        self._rng = np.random.default_rng(seed)

        df = pd.read_csv(csv_path)
        self.total_users = int(df[USER_COL].nunique())
        self.dropped_rows = 0
        self.dropped_users = 0
        if warm_items is not None:
            before = len(df)
            df = df[df[ITEM_COL].isin(warm_items)]
            df = df[df.groupby(USER_COL)[ITEM_COL].transform("size") >= 2]
            self.dropped_rows = before - len(df)
            self.dropped_users = self.total_users - int(df[USER_COL].nunique())
            if df.empty:
                raise ValueError(
                    f"warm-item filtering removed every interaction from {csv_path}"
                )
        has_time = TIMESTAMP_COL in df.columns
        # "full" uses all items as input and items[-1] as a nominal target; it
        # never reads timestamps, so it works on timeless splits (random_fraction)
        # too. Only "last"/"threshold" genuinely need time ordering.
        if (target_mode in {"last", "threshold"}) and not has_time:
            raise ValueError(
                f"target_mode={target_mode!r} needs {TIMESTAMP_COL!r} column"
            )
        if has_time:
            df = df.sort_values([USER_COL, TIMESTAMP_COL], kind="stable")
        grouped = (
            df.groupby(USER_COL, sort=True)
            .agg({ITEM_COL: list, **({TIMESTAMP_COL: list} if has_time else {})})
            .reset_index()
        )
        self._users: list[int] = grouped[USER_COL].tolist()
        self._items: list[list[int]] = grouped[ITEM_COL].tolist()
        self._times: list[list[int]] | None = (
            grouped[TIMESTAMP_COL].tolist() if has_time else None
        )

    def __len__(self) -> int:
        return len(self._users)

    @property
    def item_lists(self) -> list[list[int]]:
        """Per-user raw item-id lists (ids in 1..num_items), pre-collate."""
        return self._items

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        items = self._items[idx]
        if self.target_mode == "full":
            # All items in history — matches old pipeline's full multi-hot training.
            input_items = items
            target = items[-1]
        elif self.target_mode == "random":
            target_pos = int(self._rng.integers(0, len(items)))
            input_items = items[:target_pos] + items[target_pos + 1 :]
            target = items[target_pos]
        elif self.target_mode == "last":
            input_items = items[:-1]
            target = items[-1]
        elif self.target_mode == "threshold":
            assert self.inference_threshold is not None
            assert self._times is not None
            times = self._times[idx]
            input_items = [i for i, t in zip(items, times) if t <= self.inference_threshold]
            future_items = [i for i, t in zip(items, times) if t > self.inference_threshold]
            #todo - have multiple target items for successive eval ??
            if not future_items:
                # User has no post-threshold interactions; treat last as target.
                input_items = items[:-1]
                target = items[-1]
            else:
                target = future_items[0]
        else:
            raise ValueError(f"unknown target_mode: {self.target_mode!r}")

        multi_hot = torch.zeros(self.num_items + 1, dtype=torch.float32)
        # Items are encoded at offset 1 (PAD=0). The multi-hot dimension is `num_items + 1` to keep the PAD slot downstream models will
        # either slice it off or ignore it.
        multi_hot[input_items] = 1.0

        return {
            "user_id": torch.tensor(self._users[idx], dtype=torch.long),
            "history": multi_hot,
            "target": torch.tensor(target, dtype=torch.long),
        }


__all__ = ["MultiHotDataset", "TargetMode"]
