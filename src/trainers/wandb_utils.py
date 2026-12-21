"""W&B checkpoint persistence — log and load recommender state-dicts."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch

from src.exceptions import ArtifactNotFound


def log_checkpoint_artifact(
    run: Any,
    ckpt_path: Path,
    *,
    name: str,
    aliases: tuple[str, ...] = ("best",),
    metadata: dict | None = None,
) -> None:
    """Log a checkpoint .pt file as a W&B model artifact.

    Convention (matches LXSR): callers name the artifact
    model-{run_id} so its path resolves to
    {entity}/{project}/model-{run_id}:{alias}. Phase-2 explainer
    training loads recommenders by artifact_path rather than a
    filesystem path, keeping the artifact graph clean and reproducible.

    Args:
        run: Live wandb.Run instance (kept untyped so this module does
            not require wandb at import time for downstream callers).
        ckpt_path: Filesystem path to the .pt file to upload.
        name: Artifact name (typically f"model-{run.id}").
        aliases: Aliases to attach to the artifact version.
        metadata: Optional JSON-serializable metadata dict.
    """
    import wandb  # noqa: PLC0415

    artifact = wandb.Artifact(name=name, type="model", metadata=metadata or {})
    artifact.add_file(str(ckpt_path))
    run.log_artifact(artifact, aliases=list(aliases))


def load_state_dict_from_artifact(
    artifact_path: str,
    *,
    device: torch.device | str = "cpu",
) -> dict[str, torch.Tensor]:
    """Resolve a W&B artifact path and load the .pt it contains.

    Args:
        artifact_path: {entity}/{project}/model-{run_id}:{alias} form.
        device: Device onto which the loaded tensors are mapped.

    Returns:
        The model state_dict loaded from the artifact's .pt file.

    Raises:
        ArtifactNotFound: If the artifact contains no .pt file.
    """
    state, _ = load_recommender_from_artifact(artifact_path, device=device)
    return state


def infer_num_items(state: dict[str, Any], *, model_name: str) -> int | None:
    """Recover the item vocabulary a checkpoint was actually built with.

    A frozen recommender must be rebuilt at *its own* width, which is a property
    of the checkpoint. ``embedding.weight`` is ``num_items + 1`` rows (PAD at 0), plus one more for
    BERT4Rec's [MASK].

    Returns:
        The vocabulary size, or ``None`` for architectures without that key
        (history-vector models), where the caller should fall back to meta.json.
    """
    weight = state.get("embedding.weight")
    if weight is not None and hasattr(weight, "shape"):
        return int(weight.shape[0]) - 1 - (1 if model_name == "bert4rec" else 0)

    # History-vector models don't have an embedding table; infer from the widest
    # Linear weight's in_features (which is num_items + 1, including PAD at 0).
    in_dims = [
        int(v.shape[1])
        for v in state.values()
        if hasattr(v, "shape") and len(v.shape) == 2
    ]
    return (max(in_dims) - 1) if in_dims else None


def load_recommender_from_artifact(
    artifact_path: str,
    *,
    device: torch.device | str = "cpu",
) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    """Load both the state-dict and the architecture config for an artifact.

    A checkpoint's weights are only loadable into a model built with the
    exact architecture they were trained under (hidden_dim, num_layers,
    ...). That architecture is recovered here rather than re-derived from
    static YAML defaults, which may differ from the sweep-selected values
    the checkpoint actually used.

    Recovery order for the recommender config:

    1. ``artifact.metadata["recommender_cfg"]`` — self-contained, written
       by :func:`log_checkpoint_artifact`. Preferred: survives even if the
       producing run is deleted.
    2. ``artifact.logged_by().config["recommender"]`` — the producing run's
       logged config. Back-compat path for artifacts logged before the
       arch dump was added to metadata.

    Args:
        artifact_path: {entity}/{project}/model-{run_id}:{alias} form.
        device: Device onto which the loaded tensors are mapped.

    Returns:
        ``(state_dict, recommender_cfg)`` where ``recommender_cfg`` is the
        raw arch dict, ready for ``RecommenderCfg.model_validate``.

    Raises:
        ArtifactNotFound: If the artifact contains no .pt file, or the
            recommender config cannot be recovered from either source.
    """
    import wandb  # noqa: PLC0415

    api = wandb.Api()
    artifact = api.artifact(artifact_path, type="model")
    ckpt_dir = Path(artifact.download())
    ckpt_files = list(ckpt_dir.glob("*.pt"))
    if not ckpt_files:
        raise ArtifactNotFound(artifact_path, "no .pt files inside the artifact")
    state = torch.load(ckpt_files[0], map_location=device, weights_only=False)

    recommender_cfg = artifact.metadata.get("recommender_cfg")
    if not isinstance(recommender_cfg, dict):
        run = artifact.logged_by()
        run_cfg = dict(run.config) if run is not None else {}
        recommender_cfg = run_cfg.get("recommender")
    if not isinstance(recommender_cfg, dict):
        raise ArtifactNotFound(
            artifact_path,
            "no recommender architecture config found in artifact metadata "
            "or producing-run config; cannot rebuild the model to match the "
            "checkpoint weights",
        )
    return state, recommender_cfg


__all__ = [
    "load_recommender_from_artifact",
    "load_state_dict_from_artifact",
    "log_checkpoint_artifact",
]
