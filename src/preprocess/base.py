from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from src.preprocess.filters import FilterReport


@dataclass(frozen=True, slots=True)
class PipelineResult:
    """Summary of a preprocessing pipeline invocation.

    The artifacts are family-agnostic: the same train/val/test CSVs feed
    both sequential and history-vector torch ``Dataset`` classes.

    Attributes:
        dataset_name: Registered dataset key.
        train_path / val_path / test_path: CSV artifacts with the
            canonical ``user_id, item_id, timestamp`` columns.
        thresholds_path: Standalone JSON with ``time_threshold`` /
            ``val_time_threshold`` (consumed by the torch collate at eval).
        meta_path: JSON sidecar with encoder mappings, counts, and split
            strategy parameters.
        num_users: Distinct users after filtering.
        num_items: Distinct items after filtering.
        filter_report: What the sparsity filter removed.
    """

    dataset_name: str
    train_path: Path
    val_path: Path
    test_path: Path
    thresholds_path: Path
    meta_path: Path
    num_users: int
    num_items: int
    filter_report: FilterReport

    def as_dict(self) -> dict[str, Any]:
        """JSON-friendly representation (paths stringified)."""
        d = asdict(self)
        for k in ("train_path", "val_path", "test_path", "thresholds_path", "meta_path"):
            d[k] = str(d[k])
        return d


__all__ = ["PipelineResult"]
