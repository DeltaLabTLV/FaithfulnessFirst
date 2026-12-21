from __future__ import annotations

import csv
from collections.abc import Iterable, Sequence
from pathlib import Path

import numpy as np
import torch

from src.interpretability.fidelity.monotonic import PerUserRecord, SliceGroup


def write_results_csv(
    records: Iterable[PerUserRecord],
    *,
    path: Path,
    monotonic_values: dict[tuple[SliceGroup, int, int], float] | None = None,
) -> Path:
    """Write per-user fidelity records to a CSV.

    Schema (one row per ``(user_id, metric, explainer, item_rank, mode, kr, ke)``):

    ``user_id, explainer, item_rank, mode, ke, kr, metric, raw_value, monotonic_value``

    Strict superset of LXSR's mask CSV
    (``LXSR/scripts/recalculate_metrics.py:29``) — the monotonic
    correction is embedded so the external recalculate script becomes
    obsolete.

    Args:
        records: Flat list of per-user records (already gathered to
            rank 0 in the DDP case).
        path: Destination CSV path. Parent directories are created.
        monotonic_values: Optional ``{(group, ke, user_id): value}``
            map produced alongside the streaming records. When
            provided, the ``monotonic_value`` column is populated;
            otherwise it is left empty (raw-only dump).

    Returns:
        The CSV path written.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "user_id",
        "explainer",
        "item_rank",
        "mode",
        "ke",
        "kr",
        "metric",
        "raw_value",
        "monotonic_value",
    ]
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for rec in records:
            monotonic = (
                monotonic_values.get((rec.group, rec.ke, rec.user_id))
                if monotonic_values is not None
                else None
            )
            writer.writerow(
                {
                    "user_id": rec.user_id,
                    "explainer": rec.group.explainer,
                    "item_rank": rec.group.item_rank,
                    "mode": rec.group.mode.value,
                    "ke": rec.ke,
                    "kr": "" if rec.group.kr is None else rec.group.kr,
                    "metric": rec.group.metric,
                    "raw_value": rec.value,
                    "monotonic_value": "" if monotonic is None else monotonic,
                }
            )
    return path


def write_attributions_npz(
    *,
    explainer: str,
    item_rank: int,
    payload: dict[int, torch.Tensor],
    out_dir: Path,
    dataset: str,
    recommender: str,
) -> Path | None:
    """Dump one ``(explainer, item_rank)`` group's importance tensors to NPZ.

    File path follows ``out_dir/<dataset>_<recommender>_<explainer>_rank<r>.npz``
    so artifacts from different runs / configurations live as sibling files
    rather than nested folders — grep- and rsync-friendly.

    The NPZ holds two parallel arrays:

    * ``user_ids: [N] int64`` — the dataloader's user ids, sorted ascending.
    * ``importance: [N, L_or_num_items+1] float32`` — one row per user,
      same shape the explainer produced.

    Args:
        explainer: Registered explainer name.
        item_rank: Recommendation rank (0 = top-1).
        payload: ``{user_id: importance_row}`` map; usually from
            :meth:`AttributionCache.persistent_payload`.
        out_dir: Destination directory; created if absent.
        dataset: Dataset name (filename component).
        recommender: Recommender name (filename component).

    Returns:
        Path to the written NPZ, or ``None`` when ``payload`` is empty
        (no file is written so empty groups don't pollute the directory).
    """
    if not payload:
        return None
    out_dir.mkdir(parents=True, exist_ok=True)
    user_ids = sorted(payload.keys())
    importance = torch.stack([payload[uid] for uid in user_ids], dim=0)
    path = out_dir / f"{dataset}_{recommender}_{explainer}_rank{item_rank}.npz"
    np.savez_compressed(
        path,
        user_ids=np.asarray(user_ids, dtype=np.int64),
        importance=importance.numpy().astype(np.float32),
    )
    return path


def merge_persistent_buffers(
    buffers: Sequence[dict[tuple[str, int], dict[int, torch.Tensor]]],
) -> dict[tuple[str, int], dict[int, torch.Tensor]]:
    """Combine per-rank persistent attribution buffers into one.

    Used by the evaluator after ``dist.gather_object`` collects each
    rank's :class:`AttributionCache` persistent buffer onto rank 0.

    Args:
        buffers: One per DDP rank; each maps
            ``(explainer, item_rank) -> {user_id: importance}``.

    Returns:
        Merged map with the same key shape. With
        ``DistributedSampler(shuffle=False)`` shards are disjoint, so
        merging is a simple per-key union; if the same ``(group,
        user_id)`` appears twice, the later rank wins (idempotent under
        unchanged inputs).
    """
    merged: dict[tuple[str, int], dict[int, torch.Tensor]] = {}
    for buf in buffers:
        for group, payload in buf.items():
            merged.setdefault(group, {}).update(payload)
    return merged


__all__ = [
    "merge_persistent_buffers",
    "write_attributions_npz",
    "write_results_csv",
]
