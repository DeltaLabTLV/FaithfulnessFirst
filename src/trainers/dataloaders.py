"""DataLoader factory for (family, model, phase) configurations."""

from __future__ import annotations

import functools
import tempfile
from collections.abc import Sequence
from pathlib import Path
from typing import Literal

import pandas as pd
from torch.utils.data import DataLoader, DistributedSampler

from src.capabilities import Family
from src.datasets.history_vector import MultiHotDataset
from src.datasets.sequential import (
    SequenceDataset,
    leave_one_out_collate_fn,
    load_inference_threshold,
    mlm_collate_fn,
    next_item_collate_fn,
)
from src.datasets.tokenizer import SequenceTokenizer

Phase = Literal["train", "val", "test"]


def build_dataloader(
    csv_path: Path | Sequence[Path],
    *,
    family: Family,
    model_name: str,
    num_items: int,
    batch_size: int,
    num_workers: int,
    phase: Phase,
    thresholds_path: Path | None = None,
    tokenizer: SequenceTokenizer | None = None,
    shuffle: bool | None = None,
    distributed: bool = False,
    leave_one_out: bool = False,
    warm_items: set[int] | None = None,
    drop_cold_users: bool = False,
) -> DataLoader:
    """Build a phase-appropriate dataloader.

    The trainer loop is family-agnostic, so all family-specific choices
    (Dataset class, collate function, whether to honor
    inference_threshold) are resolved here at construction time.

    Args:
        csv_path: Path to train.csv / val.csv / test.csv. May also be a
            sequence of paths (e.g. [train.csv, val.csv]) — the CSVs are
            concatenated row-wise into a temp file before being handed to
            the underlying Dataset. Used by the final-run flow that
            retrains on train+val combined.
        family: Selects between SequenceDataset and MultiHotDataset.
        model_name: Used to pick the right collate inside the sequential
            family (bert4rec → MLM/leave-one-out; sasrec / gru4rec →
            next-item).
        num_items: Catalog size (needed for MultiHotDataset).
        batch_size: Standard DataLoader batch size.
        num_workers: Number of worker processes for data loading.
        phase: train / val / test. Controls collate + target mode +
            shuffle defaults.
        thresholds_path: thresholds.json from preprocessing. When
            present (i.e. global_time split), supplies the
            inference_threshold for label / target masking in eval
            phases.
        tokenizer: Required for the sequential family.
        shuffle: Override the default (train shuffles, val/test do not).
        distributed: When True, wrap the dataset in a
            :class:`torch.utils.data.DistributedSampler` so each DDP rank
            consumes a non-overlapping shard. ``shuffle`` is forwarded to
            the sampler; the dataloader-level ``shuffle`` is forced to
            ``False`` to avoid double-shuffling. Used by the
            explainer-eval pipeline (one rank per GPU).
        leave_one_out: SEQUENTIAL only. When True, force
            :func:`leave_one_out_collate_fn` regardless of ``model_name``
            so the eval batch yields ``labels: [B]`` (one target per
            user) — the per-row shape that fidelity metrics consume.
            Ignored for HISTORY_VECTOR (already per-row by construction).
        warm_items: Item ids the model actually saw in training. When given,
            cold interactions are dropped from the split — they are unrecallable
            as targets, and carry untrained parameters as input (an embedding
            row for SEQUENTIAL, a multi-hot dimension for HISTORY_VECTOR).
            Leave ``None`` to score every target.
        drop_cold_users: SEQUENTIAL only. ``True`` discards the whole user
            sequence instead of just the cold interactions.

    Returns:
        A configured torch.utils.data.DataLoader ready for iteration.

    Raises:
        ValueError: If family is Family.SEQUENTIAL and tokenizer is None.
    """
    if shuffle is None:
        shuffle = phase == "train"

    resolved_csv_path = _resolve_csv_path(csv_path)

    # Two boundaries in a global_time split (LXSR pattern, see
    # ``src/config_utils.py:80``):
    #   * ``val_time_threshold`` — train/val boundary; used by the sweep
    #     phase's val loader (eval on val).
    #   * ``time_threshold``      — (train+val)/test boundary; used by the
    #     final phase's test loader (eval on test after retraining on
    #     train+val).
    # Naming mirrors the phase that consumes each threshold, not the file
    # the rows came from.
    test_threshold = (
        load_inference_threshold(thresholds_path, key="time_threshold")
        if thresholds_path is not None
        else None
    )
    val_threshold = (
        load_inference_threshold(thresholds_path, key="val_time_threshold")
        if thresholds_path is not None
        else None
    )

    if family is Family.SEQUENTIAL:
        if tokenizer is None:
            raise ValueError("sequential dataloader requires a SequenceTokenizer")
        ds = SequenceDataset(
            resolved_csv_path, warm_items=warm_items, drop_cold_users=drop_cold_users
        )
        if leave_one_out:
            import functools

            collate = functools.partial(leave_one_out_collate_fn, tokenizer=tokenizer)
        else:
            collate = _pick_sequential_collate(
                model_name=model_name,
                phase=phase,
                tokenizer=tokenizer,
                inference_threshold=val_threshold if phase == "val" else test_threshold,
            )
        sampler = (
            DistributedSampler(ds, shuffle=shuffle, drop_last=False)
            if distributed
            else None
        )
        return DataLoader(
            ds,
            batch_size=batch_size,
            shuffle=False if sampler is not None else shuffle,
            sampler=sampler,
            num_workers=num_workers,
            collate_fn=collate,
            pin_memory=True,
        )

    # History-vector family — random split only.
    target_mode: Literal["random", "full"]
    if phase == "train":
        # VAE trains on full history (reconstruction target = all N items, no holdout).
        # MLP/NCF use random holdout — target is positive item in BCE loss and must not be in input.
        target_mode = "full" if model_name == "vae" else "random"
    else:
        # Eval: random held-out target, N-1 history as input (SPINREC2 semantics).
        target_mode = "random"
    ds = MultiHotDataset(
        resolved_csv_path,
        num_items=num_items,
        target_mode=target_mode,
        warm_items=warm_items,
    )
    sampler = (
        DistributedSampler(ds, shuffle=shuffle, drop_last=False)
        if distributed
        else None
    )
    return DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=False if sampler is not None else shuffle,
        sampler=sampler,
        num_workers=num_workers,
        pin_memory=True,
    )


def _pick_sequential_collate(
    *,
    model_name: str,
    phase: Phase,
    tokenizer: SequenceTokenizer,
    inference_threshold: float | None,
):
    """Choose the right sequential collate function for a (model, phase) pair.

    * BERT4Rec: MLM during training, leave-one-out at eval.
    * SASRec / GRU4Rec: next-item at every phase (successive eval).

    Args:
        model_name: Sequential model identifier (bert4rec / sasrec /
            gru4rec).
        phase: train / val / test.
        tokenizer: Shared SequenceTokenizer instance.
        inference_threshold: Forwarded to next_item_collate_fn at
            val/test so labels with timestamp <= threshold are masked
            to -100 (LXSR pattern); ignored at train.

    Returns:
        A functools.partial callable suitable for
        DataLoader(collate_fn=...).
    """
    if model_name == "bert4rec":
        if phase == "train":
            return functools.partial(mlm_collate_fn, tokenizer=tokenizer)
        return functools.partial(leave_one_out_collate_fn, tokenizer=tokenizer)
    return functools.partial(
        next_item_collate_fn,
        tokenizer=tokenizer,
        inference_threshold=inference_threshold if phase != "train" else None,
    )


def _resolve_csv_path(csv_path: Path | Sequence[Path]) -> Path:
    """Return a single CSV path, concatenating if multiple were supplied.

    A Sequence of paths is concatenated row-wise (drops exact-duplicate
    rows, matching LXSR's ``pd.concat([train, val]).drop_duplicates()``
    in ``src/recommenders/trainer.py:103``) and written to a temp file
    whose path is returned. Used by the final-run flow that retrains on
    train+val combined.

    The train+val split is timestamp-disjoint under our global_time
    split, so the dedupe is defensive — it costs nothing when the CSVs
    are already disjoint and protects against the (rare) case where the
    preprocessor wrote the same row into both.
    """
    if isinstance(csv_path, Path):
        return csv_path
    paths = list(csv_path)
    if len(paths) == 1:
        return paths[0]
    frames = [pd.read_csv(p) for p in paths]
    combined = pd.concat(frames, axis=0, ignore_index=True).drop_duplicates()
    tmp = tempfile.NamedTemporaryFile(
        mode="w", suffix=".csv", delete=False, prefix="combined_"
    )
    combined.to_csv(tmp.name, index=False)
    tmp.close()
    return Path(tmp.name)


__all__ = ["Phase", "build_dataloader"]
