"""Hydra entry point for the unified preprocessing pipeline.

Composes ``configs/preprocess.yaml`` (which defaults to ``dataset=ml1m``,
``split=global_time``, ``filters=default``), validates the resolved config
through :class:`PreprocessCfg`, and runs :func:`run_preprocess_pipeline`.

Examples::

    # Default
    RAW_DATA_DIR=/data python scripts/preprocess.py

    # Switch dataset + split
    RAW_DATA_DIR=/data python scripts/preprocess.py dataset=yahoo split=random_fraction

    # Override individual fields (Hydra dotted overrides)
    RAW_DATA_DIR=/data python scripts/preprocess.py \\
        dataset=ml1m split=global_time \\
        split.train_quantile=0.85 split.val_split_mode=by_user \\
        filters.min_items_per_user=10

    # Per-run raw path override
    RAW_DATA_DIR=/data python scripts/preprocess.py \\
        dataset=ml1m dataset.raw_path=/tmp/my_ml1m.csv
"""

from __future__ import annotations

import sys
from pathlib import Path

# Bootstrap PYTHONPATH so ``from src.X import Y`` works no matter where the
# script is invoked from (Hydra may still rewrite cwd in some modes).
_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import hydra  # noqa: E402
from omegaconf import DictConfig, OmegaConf  # noqa: E402

from src.config.schemas import PreprocessCfg  # noqa: E402
from src.preprocess.pipeline import run_preprocess_pipeline  # noqa: E402


@hydra.main(version_base=None, config_path="../configs", config_name="preprocess")
def main(cfg: DictConfig) -> None:
    print("Resolved config:")
    print(OmegaConf.to_yaml(cfg, resolve=True))

    container = OmegaConf.to_container(cfg, resolve=True)
    assert isinstance(container, dict)
    # Strip Hydra-internal keys before Pydantic validation (`extra="forbid"`).
    container.pop("hydra", None)
    preprocess_cfg = PreprocessCfg.model_validate(container)

    result = run_preprocess_pipeline(preprocess_cfg)

    print("Preprocessing complete:")
    print(f"  dataset:    {result.dataset_name}")
    print(f"  num_users:  {result.num_users}")
    print(f"  num_items:  {result.num_items}")
    print(f"  filter:     {result.filter_report}")
    print(f"  train:      {result.train_path}")
    print(f"  val:        {result.val_path}")
    print(f"  test:       {result.test_path}")
    print(f"  thresholds: {result.thresholds_path}")
    print(f"  meta:       {result.meta_path}")


if __name__ == "__main__":
    main()
