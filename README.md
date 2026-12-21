# xai_att_methods_Recsys

A unified framework for **fidelity evaluation of explanation methods for
recommender systems**. The codebase consolidates three upstream research
repositories — [LXSR](https://github.com/) (sequential recommenders:
SASRec, BERT4Rec, GRU4Rec) and
[LXR](https://github.com/DeltaLabTLV/LXR) /
[SPINRec](https://github.com/DeltaLabTLV/SPINRec) (history-vector
recommenders: MLP, VAE, NCF) — into a single Hydra/PyTorch pipeline so
that attribution methods can be compared across both families on
identical datasets, splits, and metrics.

The framework is deliberately agnostic about the form of explanation:
gradient-based (Integrated Gradients), perturbation-based (LIME, LIRE),
learned post-hoc (LXR, LXSR), path-integration (SPINRec), attention,
oracle / brute-force, and trivial baselines are all in scope.

## Repository layout

```
src/
  capabilities.py     Family + Capability enums (typed dispatch).
  config/             Pydantic schemas; Hydra/OmegaConf loaders; SplitPaths.
  preprocess/         Filters, label encoder, splitters, pipeline driver.
  datasets/           SequenceDataset, MultiHotDataset, collates, tokenizer.
  recommenders/       BaseRecommender ABC + sequential / history-vector models.
  trainers/           Family-agnostic Trainer, dataloader factory, metrics.
  interpretability/   BaseExplainer + registry; methods/ (one file per method);
                      selection.py (selection objectives + shared audit probes);
                      fidelity/ (FidelityEvaluator, perturbations, metrics,
                      monotonic + derived aggregation, dumps).
configs/              dataset/, split/, filters/, recommender/, trainer/,
                      sweep/, fidelity/, budget/ (explainer catalogs per
                      query-budget operating point — the single place methods
                      are defined), explainer_eval.yaml, train_lxr.yaml.
scripts/              preprocess.py, train.py, run_sweep.py, train_lxr.py,
                      run_lxr_sweep.py, run_explainer_eval.py.
```

`src/` is importable but not packaged; entry-point scripts self-bootstrap
`PYTHONPATH`.

## Installation

Python 3.10, virtual environment under `.venv/`:

```bash
/opt/homebrew/bin/python3.10 -m venv .venv
.venv/bin/pip install --upgrade pip
.venv/bin/pip install pydantic torch pandas pyarrow numpy \
                      hydra-core omegaconf wandb tqdm scikit-learn
```

Hydra 1.3.2 has an argparse regression on Python 3.14, so 3.10 is
pinned.

## Environment

```bash
export RAW_DATA_DIR=/path/to/raw_csvs        # raw interaction files
export DATA_OUTPUT_ROOT=/path/to/output      # processed splits, checkpoints
export WANDB_ENTITY=<your_wandb_entity>      # or WANDB_MODE=disabled
```

## Preprocessing

A single, family-agnostic preprocessing pipeline produces every artifact
that downstream training requires:

```bash
python scripts/preprocess.py dataset=ml1m
```

The defaults (`configs/preprocess.yaml`) apply iterative 5-core filtering
followed by a `global_time` split at quantiles `(0.80, 0.90)`.

### Pipeline stages

1. **Load** raw CSV (path resolved through the dataset YAML's
   `${oc.env:RAW_DATA_DIR}` interpolation).
2. **Rating filter** — applied iff `rating_col` and `rating_threshold`
   are set (e.g. Yahoo's `rating > 70`).
3. **Iterative N-core filter** — drop users with fewer than
   `min_items_per_user` and items with fewer than `min_users_per_item`,
   iterated to convergence.
4. **Label-encode** users (offset 0) and items (offset 1, leaving 0 as
   the PAD token).
5. **Split** train / validation / test (see below).
6. **Persist** CSVs together with JSON sidecars.

### Split strategies

| Strategy | Semantics | Requires `timestamp_col` | Emits time thresholds |
|---|---|---|---|
| `leave_one_out` | Per user: last item to test, second-to-last to val | yes | no |
| `global_time` | Two timestamp quantiles partition the global interaction stream; `by_time` or `by_user` validation carving | yes | **yes** |
| `random_fraction` | User-level holdout: disjoint user sets | no | no |

For `global_time`, two thresholds are emitted to `thresholds.json`:
`val_time_threshold` (train / val boundary) and `time_threshold`
((train + val) / test boundary). Both are consumed by the collate to
mask labels with `timestamp ≤ threshold` to `-100`, so the model is
exposed to the full history at evaluation but scored only on the
post-threshold continuation. This eval contract is identical across
families.

### Output layout

```
$DATA_OUTPUT_ROOT/splits/<dataset>/<strategy>/<params_dir>/
    train.csv, val.csv, test.csv
    thresholds.json        # {"time_threshold": ..., "val_time_threshold": ...}
    item_encoder.json, user_encoder.json
    meta.json              # counts, filter report, strategy params
```

The directory name encodes the strategy parameters (e.g.
`global_time/train0.80_val0.90_by_time/`), so changes to quantiles
produce a new directory rather than silently overwriting prior runs.

## Training

`scripts/train.py` composes
`configs/{dataset,recommender,trainer}/*.yaml` via Hydra, reads the
preprocessed split, and runs the family-agnostic `Trainer`. The same
loop drives sequential and history-vector models; family-specific
concerns (dataset class, collate function, threshold consumption) are
resolved by `build_dataloader`.

```bash
python scripts/train.py dataset=ml1m recommender=sasrec
python scripts/train.py dataset=ml1m recommender=mlp
python scripts/train.py dataset=ml1m recommender=vae trainer.optimizer.lr=5e-4
```

The trainer performs early stopping on the primary validation metric
(`hr@10` by default), restores the best-on-validation state-dict at end
of training, and — when W&B is enabled — logs the checkpoint as a model
artifact aliased `best`.

## Hyperparameter sweeps

`scripts/run_sweep.py` registers a W&B sweep from
`configs/sweep/<model>.yaml`, distributes trials across all visible
GPUs, and (by default) retrains the best configuration on the union of
train and validation before evaluating on the held-out test set.

```bash
python scripts/run_sweep.py --sweep sasrec --project sasrec_ml1m --count 32
```

### Parallelism

The script detects available CUDA devices (or honors
`CUDA_VISIBLE_DEVICES`) and spawns one `wandb agent` subprocess per
device, each pinned to a single GPU. The total `--count` is split
evenly across them.

```bash
# All visible devices (default).
python scripts/run_sweep.py --sweep sasrec --project sasrec_ml1m --count 32

# Subset of devices.
CUDA_VISIBLE_DEVICES=2,3 python scripts/run_sweep.py \
    --sweep sasrec --project sasrec_ml1m --count 16

# Explicit override (e.g. force two agents on a four-GPU machine).
python scripts/run_sweep.py --sweep sasrec --project sasrec_ml1m \
    --count 16 --gpus 2
```

Note that Bayesian search degrades in efficiency as parallelism rises:
concurrent trials cannot inform one another. A practical compromise is
five to ten trials per GPU.

### Final-stage retraining

After the sweep terminates, the script queries the W&B API for the run
that maximizes the sweep metric, extracts its hyperparameters, and
launches one further `scripts/train.py` invocation with `final_run=true`.
In this mode:

* The training corpus is `train.csv ∪ val.csv` (concatenated and
  deduplicated, following LXSR's convention).
* Evaluation runs on `test.csv`, with the `time_threshold` (rather than
  `val_time_threshold`) used to mask labels.
* Early stopping is disabled; the model trains for the configured
  number of epochs.
* Metrics are logged under the `test/` prefix.
* The W&B run is tagged `final_optimized` and the checkpoint artifact
  carries the alias `final` so it can be retrieved unambiguously.

Pass `--skip-final` to suppress the retraining step; `--final-tag` to
override the tag string.

### Sweep configuration

Sweep YAMLs (`configs/sweep/<model>.yaml`) follow the W&B sweep API.
The `command` block fixes any non-swept Hydra overrides (e.g.
`recommender=sasrec`); the `parameters` block declares the search
space. Currently provided: `sasrec`, `mlp`, `ncf`.

The dataset is *not* swept and is inherited from the Hydra default in
`configs/train.yaml`. To sweep over a different dataset, either modify
that default or add `dataset=<name>` to the sweep YAML's `command`.

## Explainer fidelity evaluation

`scripts/run_explainer_eval.py` is the evaluation entry point. It
composes `configs/explainer_eval.yaml`, pulls a **frozen** recommender
checkpoint (W&B artifact or local `.pt`), and runs a single pass of the
`FidelityEvaluator` over the test split, scoring every configured
explanation method against the recommender's own decisions. One pass
computes all `(explainer × metric × grid)` slices; the recommender is
queried in batches and its call count is reported for cost accounting.

```bash
# Standard cell: pick a budget operating point + the two artifacts.
python scripts/run_explainer_eval.py \
    budget=q100 dataset=ml1m recommender=sasrec \
    recommender_artifact.wandb_path=entity/proj/model-abc:best \
    lxr_artifact=entity/lxr-proj/lxr-xyz:final \
    'wandb.tags=[q100]'

# Local checkpoint instead of a W&B artifact.
python scripts/run_explainer_eval.py \
    budget=q100 dataset=ml1m recommender=mlp \
    recommender_artifact.local_path=/tmp/best_mlp.pt \
    lxr_artifact=entity/lxr-proj/lxr-xyz:final

# Run a subset of the catalog (sharding a heavy cell, or a quick check).
python scripts/run_explainer_eval.py budget=q100 ... \
    "active_explainer='spinrec,spinrec_hm,reverse'"

# Multi-GPU: torchrun shards test users across N ranks (NCCL required).
torchrun --standalone --nproc_per_node=2 scripts/run_explainer_eval.py \
    budget=q100 dataset=ml1m recommender=sasrec ...
```

`budget=<q50|q100|q1000>` selects `configs/budget/<name>.yaml` — the
iso-budget operating point that defines the full explainer catalog with
knobs solved so every budgeted method spends the same number of
recommender queries Q per explained item. `lxr_artifact` is required
whenever the `lxr` / `lxr_itf` entries are in the list (lxr_itf reads its
loss lambdas from that checkpoint).

The split is located by composing `splits_dir` from the same
`split_strategy` / `split_params` used at preprocessing, so evaluation
reads the identical test set the recommender was held out on. For a W&B
artifact the architecture is recovered from the checkpoint metadata
(sweep-selected `hidden_dim`, `num_layers`, …) before the model is
rebuilt; a bare `.pt` carries no config, so the composed `recommender`
YAML is used as-is and must match the trained architecture.

### Choosing explainers

Methods are defined in **one place: the budget files**
(`configs/budget/*.yaml`). Each file carries an `all_explainers` catalog
(entries addressable by name — this is what `active_explainer=` selects
from) and an ordered `explainers` list of interpolations into it. Do NOT
declare `explainers:` in `configs/explainer_eval.yaml` — its `_self_`
composes last and would override the budget group.

An entry is a registry `name`, an optional `alias` (display name — lets
one registered method appear several times in a run, e.g. spinrec under
different selection objectives), and a `params` dict. The registry is
open — a new method drops in as one file under
`src/interpretability/methods/` decorated with
`@register_explainer("<name>")`. Each explainer declares its supported
families and required recommender capabilities, and the framework fails
fast at construction if the recommender does not satisfy them.

Currently registered: `random`, `reverse`, `pop` (HV-only), `lime`,
`lire`, `shap`, `ig`, `spinrec`, `pls`, `lxr`, `lxr_itf`.

Search/selection methods (`spinrec`, `pls`, `lxr_itf`) additionally take
`selection_objective: del | ins | hm` (`src/interpretability/selection.py`)
— the criterion their candidate audition / subset search optimizes,
probed through the evaluator's own perturbations so selection and
grading share one scoring path. `hm` audits both a truncate and a retain
probe per candidate (2x cost — the budget files carry per-objective knob
sizes).

### Metrics and grids

`configs/fidelity/default.yaml` defines the counterfactual fidelity
surface:

| Knob | Meaning |
|---|---|
| `metrics` | Registered metrics to compute. Provided: `pos_kr_ke` (POS@(k_r,k_e)), `cdcg_ke` (deletion CDCG@k_e, truncate), `del_ke` / `ins_ke` (target-probability ratios, truncate / retain), `ins_cdcg_ke` (rank-based insertion, retain), `neg_kr_ke` (truncate_least). |
| derived `hm_ke` | Emitted automatically when both `cdcg_ke` and `ins_cdcg_ke` are configured and `monotonic=true`: per user, the harmonic mean of the paired raw (1 − cdcg_trunc, cdcg_retain) values at each k_e, then cummax over k_e, then the user mean. Keys: `{explainer}/hm_ke/rank={r}/ke={k}` (+`_raw`). |
| `ke_grid` | Explanation lengths k_e — how many top-attributed history items to perturb. |
| `kr_grid` | Recommendation cut-offs k_r (POS/NEG only; the CDCG-family ignores it). |
| `item_ranks` | Which model recommendations to explain (`0` = top-1). |
| `monotonic` | Per-user `cummin`/`cummax`-along-`k_e` correction (direction per metric). Headline scalars are corrected; a `_raw` sibling preserves the uncorrected streaming mean. |

Fidelity is measured by perturbing the k_e highest-attributed history
positions (truncate / swap) and observing the change in the
recommender's scores — a faithful explanation moves the score most.

### Outputs

Fidelity scalars are printed and, when `wandb` is configured, logged to
the `${recommender.name}_${dataset.name}_explainer_eval` project. Two
opt-in disk dumps (both `false` by default, written under the Hydra run
dir) are available: `save_artifacts` emits a per-user results CSV in
LXSR's mask-CSV schema, and `save_attributions` additionally writes raw
importance tensors as NPZ per `(explainer, item_rank)`.
