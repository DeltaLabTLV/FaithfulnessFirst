"""Typed builders for on-disk paths to preprocessed and split artifacts.

Replaces LXSR's hard-coded ``data/splitted/global_timesplit/val_by_time/{ds}/q08``
string (``config_utils.py:66,117``) with named, typed parameters. The split
strategy + its parameters drive the directory name, so changing the quantile
gives a new directory rather than silently overwriting.

Splits are **family-agnostic** — the same artifacts feed both sequential and
history-vector pipelines. Family-specific representation (e.g. building the
multi-hot matrix) is the responsibility of the torch ``Dataset`` layer, so
the on-disk layout has no ``family`` segment.

Layout under ``output_root``::

    {output_root}/
      raw/                                                 (read-only inputs)
      preprocessed/{dataset_name}/                         (filtered + encoded long-format)
      splits/{dataset_name}/{strategy}/{params_dir}/
        train.csv | val.csv | test.csv         (canonical: user_id, item_id, timestamp)
        thresholds.json                                    (time_threshold, val_time_threshold)
        item_encoder.json | user_encoder.json
        meta.json                                          (counts, filter report, strategy params)
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from src.config.schemas import (
    GlobalTimeSplit,
    LeaveOneOutSplit,
    RandomFractionSplit,
    SplitCfg,
)


def _split_params_dir(split: SplitCfg) -> str:
    """Stable directory name encoding the split parameters."""
    if isinstance(split, LeaveOneOutSplit):
        return "default"
    if isinstance(split, GlobalTimeSplit):
        return (
            f"train{split.train_quantile:.2f}"
            f"_val{split.val_quantile:.2f}"
            f"_{split.val_split_mode}"
        )
    if isinstance(split, RandomFractionSplit):
        return (
            f"test{split.test_fraction:.2f}"
            f"_val{split.val_fraction:.2f}"
            f"_seed{split.seed}"
        )
    raise ValueError(f"unknown split type: {type(split).__name__}")


@dataclass(frozen=True, slots=True)
class SplitPaths:
    """Resolved on-disk locations for one ``(dataset, split)`` pair.

    No ``family`` segment: splits are family-agnostic. Both sequential and
    history-vector training read the same parquets.
    """

    output_root: Path
    dataset_name: str
    split: SplitCfg

    @property
    def raw_dir(self) -> Path:
        return self.output_root / "raw"

    @property
    def preprocessed_dir(self) -> Path:
        return self.output_root / "preprocessed" / self.dataset_name

    @property
    def split_dir(self) -> Path:
        return (
            self.output_root
            / "splits"
            / self.dataset_name
            / self.split.strategy
            / _split_params_dir(self.split)
        )

    @property
    def train_path(self) -> Path:
        return self.split_dir / "train.csv"

    @property
    def val_path(self) -> Path:
        return self.split_dir / "val.csv"

    @property
    def test_path(self) -> Path:
        return self.split_dir / "test.csv"

    @property
    def meta_path(self) -> Path:
        return self.split_dir / "meta.json"

    @property
    def thresholds_path(self) -> Path:
        """Standalone JSON with ``time_threshold`` / ``val_time_threshold``.

        Following LXSR's ``time_threshold.pkl`` pattern: kept separate from
        ``meta.json`` so the torch ``Dataset`` / collate can load it without
        parsing the full meta sidecar. Used at eval time to mask labels
        falling before the cutoff to ``-100``.
        """
        return self.split_dir / "thresholds.json"

    def ensure_dirs(self) -> None:
        """Create the preprocessed and split output directories."""
        self.preprocessed_dir.mkdir(parents=True, exist_ok=True)
        self.split_dir.mkdir(parents=True, exist_ok=True)


__all__ = ["SplitPaths"]
