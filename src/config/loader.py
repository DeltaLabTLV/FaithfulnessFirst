"""YAML → Pydantic config loading.

Hydra resolves config composition at script entry, but standalone callers
(tests, notebooks, ad-hoc scripts) want to load a single config file by
name without spinning up a Hydra app. This module bridges that gap:

* :func:`load_dataset_cfg(name)` resolves ``configs/dataset/{name}.yaml``,
  interpolates ``${oc.env:...}`` references via OmegaConf, then validates
  through :class:`DatasetCfg`.
* :func:`list_dataset_names` enumerates the YAMLs in ``configs/dataset/``.

The Hydra entry-point scripts can reuse :func:`validate_dataset_cfg` to
turn a Hydra-resolved ``DictConfig`` into a typed ``DatasetCfg`` without
re-reading the file.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from omegaconf import DictConfig, OmegaConf

from src.config.schemas import DatasetCfg
from src.exceptions import UnknownDatasetConfig

# Repo-root-relative location of dataset YAMLs. Resolved once at import time.
# ``Path(__file__).parents[2]`` walks: loader.py → config → src → repo root.
_DATASETS_DIR = Path(__file__).resolve().parents[2] / "configs" / "dataset"


def datasets_dir() -> Path:
    """Directory where dataset YAML files live."""
    return _DATASETS_DIR


def list_dataset_names() -> list[str]:
    """Names of all bundled datasets (stems of ``configs/dataset/*.yaml``)."""
    if not _DATASETS_DIR.is_dir():
        return []
    return sorted(p.stem for p in _DATASETS_DIR.glob("*.yaml"))


def load_dataset_cfg(name: str) -> DatasetCfg:
    """Load and validate a dataset config by name.

    Raises:
        UnknownDatasetConfig: If ``configs/dataset/{name}.yaml`` is missing.
    """
    path = _DATASETS_DIR / f"{name}.yaml"
    if not path.is_file():
        raise UnknownDatasetConfig(name, list_dataset_names())
    raw = OmegaConf.load(path)
    resolved = OmegaConf.to_container(raw, resolve=True)
    return DatasetCfg.model_validate(resolved)


def validate_dataset_cfg(cfg: DictConfig | dict[str, Any]) -> DatasetCfg:
    """Validate an already-loaded config (e.g. from Hydra) as a ``DatasetCfg``."""
    if isinstance(cfg, DictConfig):
        cfg = OmegaConf.to_container(cfg, resolve=True)
    return DatasetCfg.model_validate(cfg)


__all__ = [
    "datasets_dir",
    "list_dataset_names",
    "load_dataset_cfg",
    "validate_dataset_cfg",
]
