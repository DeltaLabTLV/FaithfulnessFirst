"""Hydra entry point for training an LXR explainer.

Composes ``configs/train_lxr.yaml`` (dataset + recommender + lxr), pulls a frozen
recommender checkpoint (W&B artifact or local ``.pt``), and trains the LXR net by
the single mask-multiply counterfactual strategy. Monitoring + early stopping use
CDCG@k_e (lower is better). The trained net is saved as a self-describing
``{"state_dict", "cfg"}`` checkpoint so eval rebuilds it standalone.

Examples::

    python scripts/train_lxr.py dataset=ml1m recommender=sasrec \\
      recommender_artifact.local_path=/tmp/best_sasrec.pt \\
      lxr.lambda_pos=5.0 lxr.lambda_neg=1.0 lxr.lambda_l1=0.5

    python scripts/train_lxr.py dataset=ml1m recommender=mlp \\
      recommender_artifact.wandb_path=entity/proj/model-abc:best lxr.num_epochs=20 \\
      lxr.lambda_pos=5.0 lxr.lambda_neg=1.0 lxr.lambda_l1=0.5
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import hydra  # noqa: E402
import torch  # noqa: E402
from omegaconf import DictConfig, OmegaConf  # noqa: E402

import src.interpretability  # noqa: E402, F401  (registers explainers + metrics)
import src.recommenders  # noqa: E402, F401  (registers recommenders)
from src.capabilities import Family  # noqa: E402
from src.config.schemas import (  # noqa: E402
    DatasetCfg,
    LxrTrainCfg,
    RecommenderArtifactCfg,
    RecommenderCfg,
    WandbCfg,
)
from src.datasets.tokenizer import SequenceTokenizer  # noqa: E402
from src.interpretability.methods.lxr.architectures import build_lxr_net  # noqa: E402
from src.interpretability.methods.lxr.trainer import LxrTrainer  # noqa: E402
from src.recommenders.factory import build_recommender  # noqa: E402
from src.trainers.dataloaders import build_dataloader  # noqa: E402
from src.trainers.wandb_utils import (  # noqa: E402
    infer_num_items,
    load_recommender_from_artifact,
    log_checkpoint_artifact,
)


@hydra.main(version_base=None, config_path="../configs", config_name="train_lxr")
def main(cfg: DictConfig) -> None:
    print("Resolved config:")
    print(OmegaConf.to_yaml(cfg, resolve=True))

    container = OmegaConf.to_container(cfg, resolve=True)
    assert isinstance(container, dict)
    container.pop("hydra", None)

    dataset_cfg = DatasetCfg.model_validate(container["dataset"])
    recommender_cfg = RecommenderCfg.model_validate(container["recommender"])
    lxr_cfg = LxrTrainCfg.model_validate(container["lxr"])
    artifact_cfg = RecommenderArtifactCfg.model_validate(container["recommender_artifact"])
    wandb_cfg = (
        WandbCfg.model_validate(container["wandb"])
        if container.get("wandb") is not None
        else None
    )

    final_run = bool(container.get("final_run", False))
    final_run_tag = str(container.get("final_run_tag", "final_optimized"))

    device = "cuda" if torch.cuda.is_available() else "cpu"

    splits_dir = Path(container["splits_dir"])
    meta = json.loads((splits_dir / "meta.json").read_text())
    num_items = int(meta.get("num_items_trainval", meta["num_items"]))
    print(f"Loaded split meta: dataset={meta['dataset']} num_items={num_items}")

    # Load the frozen recommender (recover arch from the W&B artifact when present,
    # else trust the YAML-composed recommender config for a local .pt).
    state, recovered_cfg = _load_state_dict(artifact_cfg, device=device)
    if recovered_cfg is not None:
        recommender_cfg = RecommenderCfg.model_validate(recovered_cfg)
        print(f"Recovered recommender arch from artifact: {recommender_cfg.model_dump()}")
    # The frozen recommender must be rebuilt at the width it was trained with,
    ckpt_num_items = infer_num_items(state, model_name=recommender_cfg.name)
    if ckpt_num_items is not None and ckpt_num_items != num_items:
        print(f"Checkpoint vocabulary is {ckpt_num_items} (meta said {num_items}); using it")
        num_items = ckpt_num_items
    recommender = build_recommender(recommender_cfg, num_items=num_items)
    recommender.load_state_dict(state)
    recommender.to(device)
    recommender.freeze()
    family = recommender_cfg.family
    print(f"Recommender {recommender_cfg.name} loaded (frozen), family={family.value}")

    tokenizer: SequenceTokenizer | None = None
    if family is Family.SEQUENTIAL:
        max_seq_len = recommender_cfg.max_seq_len or 200
        tokenizer = SequenceTokenizer(
            num_items=num_items,
            max_seq_length=max_seq_len,
            has_mask_token=(recommender_cfg.name == "bert4rec"),
        )

    thresholds_path = splits_dir / "thresholds.json"
    thresholds_arg = thresholds_path if thresholds_path.is_file() else None
    if final_run:
        train_csv: Path | list[Path] = [splits_dir / "train.csv", splits_dir / "val.csv"]
        eval_csv = splits_dir / "test.csv"
        eval_phase = "test"
    else:
        train_csv = splits_dir / "train.csv"
        eval_csv = splits_dir / "val.csv"
        eval_phase = "val"

    # Train loader: next-item style (we only consume inputs/attention_mask or
    # history; targets are self-supervised). Val loader: eval style so the
    # FidelityEvaluator's CDCG monitoring sees one target per user.
    warm_items = set(range(1, num_items + 1))

    train_loader = build_dataloader(
        train_csv,
        family=family,
        model_name=recommender_cfg.name,
        num_items=num_items,
        batch_size=lxr_cfg.batch_size,
        num_workers=lxr_cfg.num_workers,
        phase="train",
        thresholds_path=thresholds_arg,
        tokenizer=tokenizer,
        warm_items=warm_items,
    )
    val_loader = build_dataloader(
        eval_csv,
        family=family,
        model_name=recommender_cfg.name,
        num_items=num_items,
        batch_size=lxr_cfg.batch_size,
        num_workers=lxr_cfg.num_workers,
        phase=eval_phase,
        thresholds_path=thresholds_arg,
        tokenizer=tokenizer,
        leave_one_out=(family is Family.SEQUENTIAL),
        warm_items=warm_items,
    )

    wandb_run = _maybe_init_wandb(wandb_cfg, dataset_cfg, recommender_cfg, lxr_cfg, final_run, final_run_tag)

    net = build_lxr_net(recommender, **lxr_cfg.arch)
    # Final run trains on train+val with no held-out val -> disable early stopping.
    patience = lxr_cfg.num_epochs + 1 if final_run else lxr_cfg.early_stopping_patience
    trainer = LxrTrainer(
        recommender,
        net,
        family=family,
        device=device,
        lr=lxr_cfg.lr,
        weight_decay=lxr_cfg.weight_decay,
        lambda_pos=lxr_cfg.lambda_pos,
        lambda_neg=lxr_cfg.lambda_neg,
        lambda_l1=lxr_cfg.lambda_l1,
        loss=lxr_cfg.loss,
        loss_pos=lxr_cfg.loss_pos,
        loss_neg=lxr_cfg.loss_neg,
        loss_l1=lxr_cfg.loss_l1,
        grad_clip=lxr_cfg.grad_clip,
        monitor_ke=lxr_cfg.monitor_ke,
        num_epochs=lxr_cfg.num_epochs,
        patience=patience,
        min_epochs=lxr_cfg.early_stopping_min_epochs,
        wandb_run=wandb_run,
    )

    best = trainer.fit(train_loader, val_loader, restore_best=not final_run)
    print(f"Best val/cdcg_ke: {best['cdcg_ke']:.4f}")

    ckpt_dir = Path(container["ckpt_dir"])
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    ckpt_name = f"{'final' if final_run else 'best'}_lxr_{recommender_cfg.name}.pt"
    ckpt_path = ckpt_dir / ckpt_name
    checkpoint = {
        "state_dict": net.state_dict(),
        "cfg": {
            "family": family.value,
            "arch": lxr_cfg.arch,
            "num_items": num_items,
            "recommender": recommender_cfg.name,
            # Counterfactual-loss lambdas the net was tuned with. LXR-ITF reuses
            # these at inference (its refinement loss is the same), so the sweep
            # over lambda_pos/neg/l1 tunes ITF too — no separate ITF sweep.
            "lambda_pos": lxr_cfg.lambda_pos,
            "lambda_neg": lxr_cfg.lambda_neg,
            "lambda_l1": lxr_cfg.lambda_l1,
            "loss": trainer.loss,
            "loss_pos": trainer.loss_pos,
            "loss_neg": trainer.loss_neg,
            "loss_l1": trainer.loss_l1,
        },
    }
    torch.save(checkpoint, ckpt_path)
    print(f"Saved LXR checkpoint: {ckpt_path}")

    if wandb_run is not None and wandb_cfg is not None:
        aliases = (
            (wandb_cfg.artifact_alias, "final") if final_run else (wandb_cfg.artifact_alias,)
        )
        log_checkpoint_artifact(
            wandb_run,
            ckpt_path,
            name=f"lxr-{wandb_run.id}",
            aliases=aliases,
            metadata={
                "dataset": dataset_cfg.name,
                "recommender": recommender_cfg.name,
                "lxr_cfg": lxr_cfg.model_dump(mode="json"),
                "final_run": final_run,
                "val/cdcg_ke": best["cdcg_ke"],
            },
        )
        wandb_run.finish()


def _load_state_dict(
    cfg: RecommenderArtifactCfg, *, device: str
) -> tuple[dict[str, torch.Tensor], dict | None]:
    """Recommender weights (+ arch dict for W&B artifacts; None for a local .pt)."""
    if cfg.wandb_path is not None:
        return load_recommender_from_artifact(cfg.wandb_path, device=device)
    assert cfg.local_path is not None
    return torch.load(cfg.local_path, map_location=device, weights_only=False), None


def _maybe_init_wandb(
    wandb_cfg: WandbCfg | None,
    dataset_cfg: DatasetCfg,
    recommender_cfg: RecommenderCfg,
    lxr_cfg: LxrTrainCfg,
    final_run: bool,
    final_run_tag: str,
):
    if wandb_cfg is None:
        return None
    import wandb  # noqa: PLC0415

    tags = tuple({*wandb_cfg.tags, final_run_tag}) if final_run else wandb_cfg.tags
    return wandb.init(
        project=wandb_cfg.project,
        entity=wandb_cfg.entity,
        tags=list(tags),
        config={
            "dataset": dataset_cfg.model_dump(mode="json"),
            "recommender": recommender_cfg.model_dump(mode="json"),
            "lxr": lxr_cfg.model_dump(mode="json"),
            "final_run": final_run,
        },
        job_type="lxr_train",
    )


if __name__ == "__main__":
    main()
