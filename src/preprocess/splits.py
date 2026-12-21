from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from src.config.schemas import (
    GlobalTimeSplit,
    LeaveOneOutSplit,
    RandomFractionSplit,
    SplitCfg,
)
from src.exceptions import IncompatibleSplit


@dataclass(frozen=True, slots=True)
class SplitResult:
    """Result of a split.

    ``time_threshold`` / ``val_time_threshold`` are persisted to a standalone
    ``thresholds.json`` artifact and read by the torch ``Dataset`` / collate
    at eval time to mask labels with ``timestamp <= threshold`` to ``-100``.
    Both are ``None`` for strategies without a temporal cutoff (the collate
    falls back to "last item is target"). ``meta`` carries human-readable
    strategy bookkeeping written to ``meta.json``.
    """

    train: pd.DataFrame
    val: pd.DataFrame
    test: pd.DataFrame
    time_threshold: float | None
    val_time_threshold: float | None
    meta: dict[str, Any]


class Splitter(ABC):
    """Base class for splitters consuming a long-format interaction table."""

    def __init__(self, *, user_col: str, timestamp_col: str | None) -> None:
        self.user_col = user_col
        self.timestamp_col = timestamp_col

    @abstractmethod
    def split(self, df: pd.DataFrame) -> SplitResult: ...


class LeaveOneOutSplitter(Splitter):
    """Concentric leave-one-out: train = all-but-last-2, val = all-but-last-1, test = all.

    Matches LXSR's convention so the eval loop picks the last item from each
    frame as the target. Requires ``timestamp_col`` to order per-user.
    """

    def __init__(self, *, user_col: str, timestamp_col: str) -> None:
        super().__init__(user_col=user_col, timestamp_col=timestamp_col)

    def split(self, df: pd.DataFrame) -> SplitResult:
        """Produce the concentric per-user split."""
        assert self.timestamp_col is not None
        ordered = df.sort_values([self.user_col, self.timestamp_col], kind="stable")
        time_idx_rev = ordered.groupby(self.user_col).cumcount(ascending=False)
        train = ordered[time_idx_rev >= 2]
        val = ordered[time_idx_rev >= 1]
        test = ordered
        return SplitResult(
            train=train.reset_index(drop=True),
            val=val.reset_index(drop=True),
            test=test.reset_index(drop=True),
            time_threshold=None,
            val_time_threshold=None,
            meta={"strategy": "leave_one_out"},
        )


class GlobalTimeSplitter(Splitter):
    """Temporal split at fixed quantiles of the global timestamp distribution.

    Train: interactions with ``ts <= train_threshold`` for users with at
    least two such items. Test: full histories of users whose **last**
    interaction is after the threshold (so the model sees the full session
    at eval and the threshold is used downstream to mask labels).
    Validation is carved from train either by re-splitting at
    ``val_quantile`` (``by_time``) or by holding out a random fixed-size
    user set (``by_user``).

    Requires ``timestamp_col``.
    """

    def __init__(
        self,
        *,
        user_col: str,
        timestamp_col: str,
        train_quantile: float,
        val_quantile: float,
        val_split_mode: str,
        validation_users: int = 500,
        seed: int = 42,
    ) -> None:
        super().__init__(user_col=user_col, timestamp_col=timestamp_col)
        self.train_quantile = train_quantile
        self.val_quantile = val_quantile
        self.val_split_mode = val_split_mode
        self.validation_users = validation_users
        self.seed = seed

    def split(self, df: pd.DataFrame) -> SplitResult:
        """Produce the temporal split, carving validation per ``val_split_mode``."""
        train, test, train_threshold = self._split_by_time(df, self.train_quantile)

        val_threshold: float | None = None
        if self.val_split_mode == "by_time":
            train, val, val_threshold = self._split_by_time(train, self.val_quantile)
        elif self.val_split_mode == "by_user":
            train, val = self._split_validation_by_user(train)
        else:
            raise IncompatibleSplit(
                "global_time",
                f"unknown val_split_mode {self.val_split_mode!r}",
            )

        return SplitResult(
            train=train.reset_index(drop=True),
            val=val.reset_index(drop=True),
            test=test.reset_index(drop=True),
            time_threshold=_scalar(train_threshold),
            val_time_threshold=_scalar(val_threshold),
            meta={
                "strategy": "global_time",
                "train_quantile": self.train_quantile,
                "val_quantile": self.val_quantile,
                "val_split_mode": self.val_split_mode,
            },
        )

    def _split_by_time(
        self, df: pd.DataFrame, quantile: float
    ) -> tuple[pd.DataFrame, pd.DataFrame, Any]:
        """Partition by the timestamp quantile and return (train, test, threshold)."""
        assert self.timestamp_col is not None
        ordered = df.sort_values([self.user_col, self.timestamp_col], kind="stable")
        threshold = ordered[self.timestamp_col].quantile(quantile)

        train = ordered[ordered[self.timestamp_col] <= threshold].copy()
        # Need ≥ 2 items per user for a usable sequential training context.
        user_counts = train.groupby(self.user_col).size()
        keep_users = user_counts.index[user_counts >= 2]
        train = train[train[self.user_col].isin(keep_users)]

        # Test users carry their FULL history; the threshold is used downstream
        # to mask labels so the model sees the whole session at eval.
        user_last_ts = ordered.groupby(self.user_col)[self.timestamp_col].last()
        test_users = user_last_ts.index[user_last_ts > threshold]
        test = ordered[ordered[self.user_col].isin(test_users)]
        return train, test, threshold

    def _split_validation_by_user(
        self, train: pd.DataFrame
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Hold out a random fixed-size set of users from ``train`` for validation."""
        rng = np.random.default_rng(self.seed)
        users = train[self.user_col].unique()
        size = min(self.validation_users, len(users))
        val_users = rng.choice(users, size=size, replace=False)
        val = train[train[self.user_col].isin(val_users)]
        train = train[~train[self.user_col].isin(val_users)]
        return train, val


class RandomUserSplitter(Splitter):
    """Random holdout at the *user* level.

    Disjoint user sets: ``test_fraction`` of users → test, ``val_fraction``
    of the remainder → val, rest → train. Each test/val user carries their
    FULL history. Matches LXR / SPINRec preprocessing (each user is one
    training example, test users are unseen during training). Works without
    timestamps (e.g. Pinterest); eval semantics ("which item is the
    target") are resolved at the torch ``Dataset`` layer.
    """

    def __init__(
        self,
        *,
        user_col: str,
        timestamp_col: str | None,
        test_fraction: float,
        val_fraction: float,
        seed: int,
    ) -> None:
        super().__init__(user_col=user_col, timestamp_col=timestamp_col)
        self.test_fraction = test_fraction
        self.val_fraction = val_fraction
        self.seed = seed

    def split(self, df: pd.DataFrame) -> SplitResult:
        """Produce the random user-level split."""
        rng = np.random.default_rng(self.seed)
        users = np.array(df[self.user_col].unique())
        rng.shuffle(users)

        n = len(users)
        n_test = int(round(n * self.test_fraction))
        n_val = int(round(n * self.val_fraction))
        test_users = set(users[:n_test])
        val_users = set(users[n_test : n_test + n_val])

        is_test = df[self.user_col].isin(test_users)
        is_val = df[self.user_col].isin(val_users)
        test = df[is_test]
        val = df[is_val]
        train = df[~(is_test | is_val)]

        return SplitResult(
            train=train.reset_index(drop=True),
            val=val.reset_index(drop=True),
            test=test.reset_index(drop=True),
            time_threshold=None,
            val_time_threshold=None,
            meta={
                "strategy": "random_fraction",
                "test_fraction": self.test_fraction,
                "val_fraction": self.val_fraction,
                "seed": self.seed,
                "num_train_users": int(n - n_test - n_val),
                "num_val_users": n_val,
                "num_test_users": n_test,
            },
        )


def build_splitter(
    cfg: SplitCfg,
    *,
    user_col: str,
    timestamp_col: str | None,
    validation_users: int = 500,
    seed: int = 42,
) -> Splitter:
    """Build the appropriate splitter from a typed split config.

    Raises:
        IncompatibleSplit: When a time-based strategy is requested on a
            dataset without a timestamp column.
    """
    if isinstance(cfg, LeaveOneOutSplit):
        if timestamp_col is None:
            raise IncompatibleSplit(
                "leave_one_out", "requires timestamp_col on the dataset"
            )
        return LeaveOneOutSplitter(user_col=user_col, timestamp_col=timestamp_col)
    if isinstance(cfg, GlobalTimeSplit):
        if timestamp_col is None:
            raise IncompatibleSplit(
                "global_time", "requires timestamp_col on the dataset"
            )
        return GlobalTimeSplitter(
            user_col=user_col,
            timestamp_col=timestamp_col,
            train_quantile=cfg.train_quantile,
            val_quantile=cfg.val_quantile,
            val_split_mode=cfg.val_split_mode,
            validation_users=validation_users,
            seed=seed,
        )
    if isinstance(cfg, RandomFractionSplit):
        return RandomUserSplitter(
            user_col=user_col,
            timestamp_col=timestamp_col,
            test_fraction=cfg.test_fraction,
            val_fraction=cfg.val_fraction,
            seed=cfg.seed,
        )
    raise ValueError(f"unknown split config: {type(cfg).__name__}")


def _scalar(value: Any) -> float | None:
    """Coerce numpy / pandas scalars to plain Python floats for JSON serialization."""
    if value is None:
        return None
    if hasattr(value, "item"):
        return float(value.item())
    return float(value)


__all__ = [
    "GlobalTimeSplitter",
    "LeaveOneOutSplitter",
    "RandomUserSplitter",
    "SplitResult",
    "Splitter",
    "build_splitter",
]
