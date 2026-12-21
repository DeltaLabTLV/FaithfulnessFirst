from __future__ import annotations

import copy
from typing import Any

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.capabilities import Capability, Family
from src.datasets.tokenizer import PAD_IDX
from src.interpretability.cudnn_utils import no_cudnn_rnn_backward, recommender_has_rnn
from src.interpretability.fidelity import DumpSpec, FidelityEvaluator, MetricSpec
from src.interpretability.methods.lxr.explainer import LXRExplainer
from src.interpretability.methods.lxr.loss import combined_loss, infer_score_mode, resolve_loss_terms
from src.recommenders.base import BaseRecommender


def _seq_embeddings(recommender: BaseRecommender, input_ids: torch.Tensor) -> torch.Tensor:
    """Item embeddings ``forward_from_emb`` consumes: scaled for transformers, raw for GRU."""
    embed_tokens = getattr(recommender, "embed_tokens", None)
    if embed_tokens is not None:
        return embed_tokens(input_ids)
    return recommender.embedding_layer()(input_ids)


class LxrTrainer:
    """Trains an LXR net by the single mask-multiply counterfactual strategy.

    The recommender is frozen; only the LXR net learns. Targets are
    self-supervised (the recommender's own top-1). Validation/early-stopping use
    CDCG@k_e (lower is better) via a minimal :class:`FidelityEvaluator` pass.
    """

    def __init__(
        self,
        recommender: BaseRecommender,
        net: nn.Module,
        *,
        family: Family,
        device: torch.device | str = "cpu",
        lr: float = 1e-3,
        weight_decay: float = 0.0,
        lambda_pos: float,
        lambda_neg: float,
        lambda_l1: float,
        loss: str = "ce",
        loss_pos: str | None = None,
        loss_neg: str | None = None,
        loss_l1: str | None = None,
        grad_clip: float = 1.0,
        monitor_ke: tuple[int, ...] = (1, 5, 10),
        num_epochs: int = 30,
        patience: int = 5,
        min_epochs: int = 1,
        wandb_run: Any = None,
    ) -> None:
        self.device = torch.device(device)
        self.recommender = recommender.to(self.device)
        self.recommender.freeze()

        self._recommender_has_rnn = recommender_has_rnn(self.recommender)
        self.net = net.to(self.device)
        self.family = family
        self.lambda_pos = lambda_pos
        self.lambda_neg = lambda_neg
        self.lambda_l1 = lambda_l1
        self.loss_pos, self.loss_neg, self.loss_l1 = resolve_loss_terms(
            loss, loss_pos, loss_neg, loss_l1
        )
        if family is Family.SEQUENTIAL and "logit" in (self.loss_pos, self.loss_neg, self.loss_l1):
            raise ValueError(
                "logit loss terms support history-vector recommenders only"
            )
        self._loss_kwargs = {
            "loss_pos": self.loss_pos,
            "loss_neg": self.loss_neg,
            "loss_l1": self.loss_l1,
        }
        if "logit" in (self.loss_pos, self.loss_neg):
            self._loss_kwargs["score_mode"] = infer_score_mode(self.recommender)
        self.loss = loss
        self.grad_clip = grad_clip
        self.monitor_ke = tuple(monitor_ke)
        self.num_epochs = num_epochs
        self.patience = patience
        self.min_epochs = min_epochs
        self.wandb_run = wandb_run

        params = [p for p in self.net.parameters() if p.requires_grad]
        self.optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay)
        # Reused across epochs; reads the live net weights each validation pass.
        self._eval_explainer = LXRExplainer(recommender, net=net, device=self.device)

    def _to_device(self, batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        return {k: v.to(self.device) if torch.is_tensor(v) else v for k, v in batch.items()}

    def _targets(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        """Self-supervised top-1 (argmax over the catalog, PAD excluded)."""
        with torch.no_grad():
            if self.family is Family.SEQUENTIAL:
                logits = self.recommender(batch["inputs"], batch["attention_mask"])
                query = self.recommender.gather_last_hidden(logits, batch["attention_mask"])
            else:
                query = self.recommender(batch["history"])
            query = query.clone()
            query[:, PAD_IDX] = float("-inf")  # never choose PAD
            if self.family is Family.SEQUENTIAL:
                # Seen tokens stay eligible (matches the evaluator's target
                # resolution); only BERT4Rec carries a non-item [MASK] column.
                if Capability.HAS_MASK_TOKEN in self.recommender.capabilities:
                    query[:, self.recommender.num_items + 1:] = float("-inf")
            else:
                # HV: exclude items the user already has (paper Eq. 3: target j
                # s.t. x_u[j]=0) — matches the evaluator, whose HV
                # full_sort_predict masks history to -inf. Without this a strong
                # recommender's raw argmax lands on a history item, so LXR
                # learns to "explain" preserving an already-seen item ->
                # degenerate.
                query[batch["history"] > 0] = float("-inf")
            return query.argmax(dim=1)

    def _step(self, batch: dict[str, torch.Tensor]) -> tuple[torch.Tensor, dict[str, float]]:
        target = self._targets(batch)
        if self.family is Family.SEQUENTIAL:
            ids, attn = batch["inputs"], batch["attention_mask"]
            mask = self.net(ids, attn, target)  # [B, L]
            emb = _seq_embeddings(self.recommender, ids).detach()  # [B, L, H]
            keep = self.recommender.forward_from_emb(mask.unsqueeze(-1) * emb, attn)
            remove = self.recommender.forward_from_emb((1.0 - mask).unsqueeze(-1) * emb, attn)
            logits_keep = self.recommender.gather_last_hidden(keep, attn)
            logits_remove = self.recommender.gather_last_hidden(remove, attn)
            explainable = attn != 0
        else:
            history = batch["history"]
            mask = self.net(history, target)  # [B, V]
            logits_keep = self.recommender(mask * history)
            logits_remove = self.recommender((1.0 - mask) * history)
            explainable = history > 0
        return combined_loss(
            logits_keep=logits_keep,
            logits_remove=logits_remove,
            mask=mask,
            target=target,
            explainable_mask=explainable,
            lambda_pos=self.lambda_pos,
            lambda_neg=self.lambda_neg,
            lambda_l1=self.lambda_l1,
            **self._loss_kwargs,
        )

    @no_cudnn_rnn_backward
    def _train_epoch(self, loader: DataLoader, epoch: int) -> dict[str, float]:
        self.net.train()
        sums: dict[str, float] = {}
        n = 0
        for batch in tqdm(loader, desc=f"lxr train epoch {epoch}", leave=False):
            batch = self._to_device(batch)
            loss, comps = self._step(batch)
            self.optimizer.zero_grad()
            loss.backward()
            if self.grad_clip > 0:
                nn.utils.clip_grad_norm_(self.net.parameters(), self.grad_clip)
            self.optimizer.step()
            for k, v in comps.items():
                sums[k] = sums.get(k, 0.0) + v
            n += 1
        return {k: v / max(n, 1) for k, v in sums.items()}

    def _validate(self, loader: DataLoader) -> float:
        """Mean CDCG@k_e over ``monitor_ke`` at rank 0 / truncate (lower is better)."""
        evaluator = FidelityEvaluator(
            recommender=self.recommender,
            explainers=[self._eval_explainer],
            metric_specs=[MetricSpec(name="cdcg_ke", params={})],
            family=self.family,
            ke_grid=list(self.monitor_ke),
            kr_grid=[10], #a dummy CDCG ignores kr
            item_ranks=[0],
            device=self.device,
            monotonic=False,
            dump=DumpSpec(),
        )
        # monotonic=False above is load-bearing: it keeps the headline scalar
        # under the plain key. With monotonic correction on, these keys would
        # carry corrected values and gain `_raw` siblings, and this lookup would
        # need to change or it would silently return inf (disabling early stop).
        scalars = evaluator.evaluate(loader).scalars
        keys = [f"lxr/cdcg_ke/rank=0/mode=truncate/ke={ke}" for ke in self.monitor_ke]
        vals = [scalars[k] for k in keys if k in scalars]
        return sum(vals) / len(vals) if vals else float("inf")

    def fit(
        self,
        train_loader: DataLoader,
        val_loader: DataLoader,
        *,
        restore_best: bool = True,
    ) -> dict[str, float]:
        """Train; by default restore the best-monitored checkpoint at the end.

        ``restore_best=False`` keeps the LAST epoch's weights instead — final
        runs (train+val, test-monitored) must use this: restoring the best
        test-monitored epoch would be checkpoint selection on the test set.
        The returned best metric is reporting-only in that mode.
        """
        best = float("inf")
        best_state: dict[str, torch.Tensor] | None = None
        no_improve = 0
        for epoch in range(self.num_epochs):
            train_metrics = self._train_epoch(train_loader, epoch)
            val_cdcg = self._validate(val_loader)
            print(
                f"[lxr] epoch {epoch}: "
                + " ".join(f"train/{k}={v:.4f}" for k, v in train_metrics.items())
                + f" val/cdcg_ke={val_cdcg:.4f}"
            )
            if self.wandb_run is not None:
                self.wandb_run.log(
                    {
                        **{f"train/{k}": v for k, v in train_metrics.items()},
                        "val/cdcg_ke": val_cdcg,
                        "epoch": epoch,
                    }
                )
            if val_cdcg < best:
                best = val_cdcg
                if restore_best:
                    best_state = copy.deepcopy(self.net.state_dict())
                no_improve = 0
            else:
                no_improve += 1
                if no_improve >= self.patience and epoch + 1 >= self.min_epochs:
                    print(f"[lxr] early stopping at epoch {epoch} (best val/cdcg_ke={best:.4f})")
                    break
        if best_state is not None:
            self.net.load_state_dict(best_state)
        return {"cdcg_ke": best}


__all__ = ["LxrTrainer"]
