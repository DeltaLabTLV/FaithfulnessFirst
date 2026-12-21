"""Typed Pydantic schemas for Hydra-supplied configuration.

Hydra/OmegaConf hands us nested dicts at runtime. We validate them through
these schemas at the boundary so the rest of the codebase sees typed,
immutable objects instead of ``DictConfig`` / ``Any``. This eliminates the
"OmegaConf-dict-everywhere" pattern inherited from upstream and gives us
fail-fast validation at CLI entry.

Conventions:

* All schemas are ``frozen`` — configs are construction-time immutable.
* All schemas reject unknown keys (``extra="forbid"``) so typos in YAML
  surface at parse time, not at silent default-value time.
* Split strategies form a discriminated union on ``strategy`` so each
  carries only the fields it actually needs (parameterized quantiles,
  random-fraction seed, etc.) — no string-bag of optional knobs.
"""

from __future__ import annotations

from pathlib import Path
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from src.capabilities import Family


# ---------------------------------------------------------------------------
# Split strategies — discriminated union.
# Replaces LXSR's stringly-typed branching on ``split_strategy``.
# ---------------------------------------------------------------------------


class LeaveOneOutSplit(BaseModel):
    """For each user, last item → test, second-to-last → val, rest → train.

    Used by sequential recsys (LXSR, classical SASRec/BERT4Rec/GRU4Rec eval).
    """

    model_config = ConfigDict(extra="forbid", frozen=True)
    strategy: Literal["leave_one_out"] = "leave_one_out"


class GlobalTimeSplit(BaseModel):
    """Temporal split at fixed quantiles of the global timestamp distribution.

    Replaces LXSR's hard-coded ``q08`` (``config_utils.py:66,117``) with named,
    typed quantile fields.

    The two quantiles live on **different timelines**, which is easy to
    misread. ``train_quantile`` cuts the global timestamp distribution into
    train / test. ``val_quantile`` is then applied *inside the resulting train
    frame* (see :meth:`~src.preprocess.splits.GlobalTimeSplitter.split`), so it
    is a fraction of the training period, not of global time. Concretely,
    ``train_quantile=0.8, val_quantile=0.8`` yields train = first 64 % of global
    time, val = the following 16 %, test = the final 20 %. The two values are
    therefore independent and need no ordering relation — in particular
    ``val_quantile == train_quantile`` is meaningful and allowed.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)
    strategy: Literal["global_time"] = "global_time"
    train_quantile: Annotated[float, Field(gt=0.0, lt=1.0)] = 0.8
    val_quantile: Annotated[float, Field(gt=0.0, lt=1.0)] = 0.9
    val_split_mode: Literal["by_time", "by_user"] = "by_time"


class RandomFractionSplit(BaseModel):
    """User-level random holdout. Test/val users are entirely held out.

    Matches LXR / SPINRec history-vector preprocessing (each user is a
    training example; test users are unseen during training). Also works
    for sequential pipelines — the torch Dataset falls back to "last item
    is target" semantics when no ``time_threshold`` is set.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)
    strategy: Literal["random_fraction"] = "random_fraction"
    test_fraction: Annotated[float, Field(gt=0.0, lt=1.0)] = 0.2
    val_fraction: Annotated[float, Field(gt=0.0, lt=1.0)] = 0.1
    seed: Annotated[int, Field(ge=0)] = 42

    @model_validator(mode="after")
    def _fractions_sum(self) -> RandomFractionSplit:
        if self.test_fraction + self.val_fraction >= 1.0:
            raise ValueError(
                f"test_fraction ({self.test_fraction}) + val_fraction "
                f"({self.val_fraction}) must be < 1.0"
            )
        return self


SplitCfg = Annotated[
    LeaveOneOutSplit | GlobalTimeSplit | RandomFractionSplit,
    Field(discriminator="strategy"),
]


# ---------------------------------------------------------------------------
# Filtering + dataset specs.
# ---------------------------------------------------------------------------


class FilterCfg(BaseModel):
    """Iterative N-core sparsity filter applied during preprocessing."""

    model_config = ConfigDict(extra="forbid", frozen=True)
    min_items_per_user: Annotated[int, Field(ge=1)] = 5
    min_users_per_item: Annotated[int, Field(ge=1)] = 5
    drop_consecutive_repeats: bool = False


class DatasetCfg(BaseModel):
    """Resolved dataset configuration — what the preprocess pipeline consumes.

    Datasets are family-agnostic: the same raw interaction file feeds either
    sequential modeling (which uses ``timestamp_col`` to order events) or
    history-vector modeling (which ignores ordering). The choice of family
    is made at preprocess / training time, not here.

    ``raw_path`` points at the raw on-disk file; ``user_col`` / ``item_col``
    / ``timestamp_col`` give the column mapping into the canonical
    ``(user_id, item_id, timestamp)`` schema. Datasets without timestamps
    (e.g. Pinterest) can only feed history-vector pipelines — that check
    happens at preprocess invocation, not at config construction.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)
    name: str
    raw_path: Path
    user_col: str
    item_col: str
    timestamp_col: str | None = None  # Datasets like Pinterest lack one.
    rating_col: str | None = None
    rating_threshold: float | None = None  # e.g., Yahoo keeps ratings > 70.
    format: Literal["csv", "tsv", "dat", "json"] = "csv"
    csv_sep: str = ","

    @property
    def supports_temporal(self) -> bool:
        """True iff the dataset has a timestamp column usable for sequential modeling."""
        return self.timestamp_col is not None


class PreprocessCfg(BaseModel):
    """Top-level preprocess invocation: dataset × filters × split."""

    model_config = ConfigDict(extra="forbid", frozen=True)
    dataset: DatasetCfg
    filters: FilterCfg = Field(default_factory=FilterCfg)
    split: SplitCfg = Field(default_factory=GlobalTimeSplit)
    output_root: Path


# ---------------------------------------------------------------------------
# Recommender architecture config.
# ---------------------------------------------------------------------------


class RecommenderCfg(BaseModel):
    """Architecture-level recommender config.

    Family-specific fields (e.g. ``num_heads`` for transformers) live here
    as ``Optional``; validation enforces that they're present iff the
    family/model needs them. Keeps a single schema across both families
    without subclass explosion.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)
    name: Literal["sasrec", "bert4rec", "gru4rec", "mlp", "vae", "ncf"]
    family: Family
    hidden_dim: Annotated[int, Field(ge=8)]
    dropout: Annotated[float, Field(ge=0.0, le=1.0)] = 0.2

    # Sequential-family knobs.
    num_layers: Annotated[int, Field(ge=1)] | None = None
    num_heads: Annotated[int, Field(ge=1)] | None = None
    max_seq_len: Annotated[int, Field(ge=1)] | None = None

    # VAE-specific knobs (history-vector family).
    encoder_dims: list[Annotated[int, Field(ge=1)]] | None = None  # latent_dim = encoder_dims[-1]
    latent_dim: Annotated[int, Field(ge=1)] | None = None
    kl_weight: Annotated[float, Field(ge=0.0)] | None = None
    total_anneal_steps: Annotated[int, Field(ge=0)] | None = None  # 0/None disables KL annealing

    beta: Annotated[float, Field(ge=0.0)] | None = None  # negative-loss weight (mlp/ncf only)

    label_smoothing: Annotated[float, Field(ge=0.0, lt=1.0)] | None = None  # sequential-only

    @model_validator(mode="after")
    def _validate_family_consistency(self) -> RecommenderCfg:
        seq_fields = ("num_layers", "num_heads", "max_seq_len")
        vae_fields = ("encoder_dims", "latent_dim", "kl_weight", "total_anneal_steps")
        hv_models = {"mlp", "vae", "ncf"}
        seq_models = {"sasrec", "bert4rec", "gru4rec"}
        transformer_models = {"sasrec", "bert4rec"}

        if (self.name in hv_models) != (self.family is Family.HISTORY_VECTOR):
            raise ValueError(
                f"recommender {self.name!r} does not belong to family "
                f"{self.family.value!r}"
            )
        if self.name in seq_models and self.family is not Family.SEQUENTIAL:
            raise ValueError(
                f"recommender {self.name!r} requires family SEQUENTIAL"
            )

        if self.family is Family.HISTORY_VECTOR:
            for f in (*seq_fields, "label_smoothing"):
                if getattr(self, f) is not None:
                    raise ValueError(
                        f"history-vector recommender must not set {f!r}"
                    )
        elif self.name in transformer_models:
            missing = [f for f in seq_fields if getattr(self, f) is None]
            if missing:
                raise ValueError(
                    f"{self.name!r} requires fields: {', '.join(missing)}"
                )
        elif self.name == "gru4rec" and self.num_layers is None:
            raise ValueError(f"{self.name!r} requires fields: num_layers")

        if self.name != "vae":
            for f in vae_fields:
                if getattr(self, f) is not None:
                    raise ValueError(
                        f"only the VAE recommender may set {f!r}"
                    )
        if self.name not in {"ncf", "mlp"} and self.beta is not None:
            raise ValueError("only the MLP / NCF recommenders may set 'beta'")
        return self


# ---------------------------------------------------------------------------
# Optimizer / scheduler / trainer.
# ---------------------------------------------------------------------------


class OptimizerCfg(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    name: Literal["adam", "adamw"] = "adamw"
    lr: Annotated[float, Field(gt=0.0)] = 1e-3
    weight_decay: Annotated[float, Field(ge=0.0)] = 1e-3


class SchedulerCfg(BaseModel):
    """LR scheduler. ``none`` keeps LR constant (LXSR default — we provide warmup)."""

    model_config = ConfigDict(extra="forbid", frozen=True)
    name: Literal["none", "cosine_warmup", "step"] = "cosine_warmup"
    warmup_steps: Annotated[int, Field(ge=0)] = 0
    # Used only by ``step``.
    decay_epochs: Annotated[int, Field(ge=1)] = 10
    decay_gamma: Annotated[float, Field(gt=0.0, lt=1.0)] = 0.1


class TrainerCfg(BaseModel):
    """Training-loop hyperparameters + infra wiring."""

    model_config = ConfigDict(extra="forbid", frozen=True)
    batch_size: Annotated[int, Field(ge=1)] = 256
    num_epochs: Annotated[int, Field(ge=1)] = 100
    optimizer: OptimizerCfg = Field(default_factory=OptimizerCfg)
    scheduler: SchedulerCfg = Field(default_factory=SchedulerCfg)
    # SPINRec's stricter 3-epoch patience is the default; LXR's 4 is selectable.
    early_stopping_patience: Annotated[int, Field(ge=1)] = 3
    early_stopping_min_epochs: Annotated[int, Field(ge=0)] = 5
    eval_every_n_epochs: Annotated[int, Field(ge=1)] = 1
    deterministic: bool = True
    seed: Annotated[int, Field(ge=0)] = 42
    num_workers: Annotated[int, Field(ge=0)] = 4


class LxrTrainCfg(BaseModel):
    """LXR explainer-training hyperparameters (single mask-multiply strategy)."""

    model_config = ConfigDict(extra="forbid", frozen=True)
    num_epochs: Annotated[int, Field(ge=1)] = 30
    batch_size: Annotated[int, Field(ge=1)] = 128
    lr: Annotated[float, Field(gt=0.0)] = 1e-3
    weight_decay: Annotated[float, Field(ge=0.0)] = 0.0
    lambda_pos: Annotated[float, Field(ge=0.0)]
    lambda_neg: Annotated[float, Field(ge=0.0)]
    lambda_l1: Annotated[float, Field(ge=0.0)]
    loss: Literal["ce", "logit"] = "ce"
    loss_pos: Literal["ce", "logit"] | None = None
    loss_neg: Literal["ce", "logit"] | None = None
    loss_l1: Literal["ce", "logit"] | None = None
    grad_clip: Annotated[float, Field(ge=0.0)] = 1.0
    num_workers: Annotated[int, Field(ge=0)] = 4
    early_stopping_patience: Annotated[int, Field(ge=1)] = 5
    early_stopping_min_epochs: Annotated[int, Field(ge=0)] = 1
    monitor_ke: tuple[Annotated[int, Field(ge=1)], ...] = (1, 5, 10)
    dropout: Annotated[float, Field(ge=0.0, le=1.0)] = 0.1
    # Sequential transformer net.
    n_head: Annotated[int, Field(ge=1)] = 2
    num_layers: Annotated[int, Field(ge=1)] = 2
    freeze_item_embedding: bool = True
    # History-vector MLP net.
    expl_dim: Annotated[int, Field(ge=1)] = 128

    @property
    def arch(self) -> dict:
        """Kwargs for ``build_lxr_net`` (irrelevant ones ignored per family)."""
        return {
            "n_head": self.n_head,
            "num_layers": self.num_layers,
            "dropout": self.dropout,
            "freeze_item_embedding": self.freeze_item_embedding,
            "expl_dim": self.expl_dim,
        }


# ---------------------------------------------------------------------------
# W&B logging + sweep.
# ---------------------------------------------------------------------------


class WandbCfg(BaseModel):
    """W&B run settings. ``entity`` falls back to the ``WANDB_ENTITY`` env var."""

    model_config = ConfigDict(extra="forbid", frozen=True)
    project: str
    entity: str | None = None
    tags: tuple[str, ...] = ()
    artifact_alias: str = "best"


class SweepCfg(BaseModel):
    """W&B sweep grid declaration.

    ``parameters`` is the raw W&B sweep ``parameters`` dict (see W&B docs);
    we keep it as ``dict[str, dict]`` rather than typing every search-space
    variant — W&B's own SDK is the source of truth there.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)
    method: Literal["grid", "random", "bayes"] = "bayes"
    metric_name: str = "val/recall_at_10"
    metric_goal: Literal["maximize", "minimize"] = "maximize"
    parameters: dict[str, dict]
    count: Annotated[int, Field(ge=1)] = 20


# ---------------------------------------------------------------------------
# Explainer eval — fidelity-evaluation configuration.
# ---------------------------------------------------------------------------


class ExplainerCfg(BaseModel):
    """One explanation method to evaluate.

    ``name`` selects the registered explainer (see
    :func:`src.interpretability.register_explainer`); ``params`` is forwarded
    to that explainer's builder. Free-form ``dict`` because per-method
    knobs (LIME ``num_samples``, SpinRec ``num_baselines``, etc.) vary
    too widely to bind in a typed schema at this layer.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)
    name: str
    params: dict = Field(default_factory=dict)


class FidelityMetricCfg(BaseModel):
    """One fidelity metric to evaluate, mirroring :class:`ExplainerCfg`."""

    model_config = ConfigDict(extra="forbid", frozen=True)
    name: str
    params: dict = Field(default_factory=dict)


class FidelityCfg(BaseModel):
    """Fidelity-evaluator wiring: grids, metrics, item ranks.

    ``ke_grid`` and ``kr_grid`` are iterated by the evaluator; metrics
    with ``depends_on_kr=False`` ignore ``kr_grid``. ``item_ranks`` picks
    which model recommendations to attribute (0 = top-1).

    ``monotonic`` (Phase-2-Step-1b): when ``True``, every slice emits two
    scalars — the headline (monotonic-corrected via per-user ``cummin``
    along the ``ke`` axis, matching the LXSR-paper protocol
    ``LXSR/scripts/recalculate_metrics.py``) and a ``_raw``-suffixed
    sibling that preserves the uncorrected streaming mean. Setting
    ``monotonic=false`` skips the rank-0 post-pass and falls back to
    the Phase-2-Step-1 behavior (raw only, under the unsuffixed key).

    ``save_artifacts`` / ``save_attributions`` (Phase-2-Step-1b, both
    default ``False``): opt-in disk dumps under ``hydra.run.dir``.
    ``save_artifacts`` writes a per-user CSV mirroring LXSR's mask CSV
    schema (with the monotonic correction embedded);
    ``save_attributions`` additionally writes raw importance tensors as
    NPZ per ``(explainer, item_rank)``. Default off because the
    attribution buffer can grow to hundreds of MB on history-vector
    datasets.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)
    metrics: tuple[FidelityMetricCfg, ...]
    ke_grid: tuple[Annotated[int, Field(ge=1)], ...] = (1, 5, 10)
    kr_grid: tuple[Annotated[int, Field(ge=1)], ...] = (10, 20)
    item_ranks: tuple[Annotated[int, Field(ge=0)], ...] = (0,)
    monotonic: bool = True
    save_artifacts: bool = False
    save_attributions: bool = False


class RecommenderArtifactCfg(BaseModel):
    """Where to pull a trained recommender checkpoint from for eval.

    Either ``wandb_path`` (``"entity/project/name:alias"``) or
    ``local_path`` must be set. ``wandb_path`` takes precedence when both
    are present.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)
    wandb_path: str | None = None
    local_path: Path | None = None

    @model_validator(mode="after")
    def _at_least_one_source(self) -> RecommenderArtifactCfg:
        if self.wandb_path is None and self.local_path is None:
            raise ValueError(
                "RecommenderArtifactCfg requires either wandb_path or local_path"
            )
        return self


__all__ = [
    "DatasetCfg",
    "ExplainerCfg",
    "FidelityCfg",
    "FidelityMetricCfg",
    "FilterCfg",
    "GlobalTimeSplit",
    "LeaveOneOutSplit",
    "LxrTrainCfg",
    "OptimizerCfg",
    "PreprocessCfg",
    "RandomFractionSplit",
    "RecommenderArtifactCfg",
    "RecommenderCfg",
    "SchedulerCfg",
    "SplitCfg",
    "SweepCfg",
    "TrainerCfg",
    "WandbCfg",
]
