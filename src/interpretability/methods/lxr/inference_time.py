from __future__ import annotations

import copy
from dataclasses import replace as dc_replace

import torch

from src.capabilities import Capability, Family
from src.interpretability.base import BaseExplainer
from src.interpretability.cudnn_utils import no_cudnn_rnn_backward
from src.interpretability.inputs import Attributions, ExplainInput
from src.interpretability.selection import CandidateAuditor, build_selection_objective
from src.interpretability.methods.lxr.architectures import build_lxr_net
from src.interpretability.methods.lxr.explainer import _arch_kwargs, load_lxr_checkpoint
from src.interpretability.methods.lxr.loss import combined_loss, infer_score_mode, resolve_loss_terms
from src.interpretability.methods.lxr.trainer import _seq_embeddings
from src.interpretability.registry import register_explainer
from src.recommenders.base import BaseRecommender


def _row(inp: ExplainInput, b: int) -> ExplainInput:
    """Single-row view of a batch ExplainInput (keeps the family contract)."""
    sl = slice(b, b + 1)
    return dc_replace(
        inp,
        items_to_explain=inp.items_to_explain[sl],
        user_ids=inp.user_ids[sl],
        input_ids=None if inp.input_ids is None else inp.input_ids[sl],
        attention_mask=None if inp.attention_mask is None else inp.attention_mask[sl],
        history=None if inp.history is None else inp.history[sl],
        attributable_mask=(
            None if inp.attributable_mask is None else inp.attributable_mask[sl]
        ),
    )


class LXRITFExplainer(BaseExplainer):
    """LXR-ITF — inference-time finetuning of a trained LXR net.

    Consumes an already-trained LXR net (no extra training). Two refinement
    strategies are available, selected via ``refine_target``:

    * ``refine_target="mask"`` (default) — refine *with respect to the
      recommendation system*: seed the mask from the LXR net, then refine the
      mask *logits* themselves with ``n_steps`` Adam steps under the same
      counterfactual loss (the net's own weights stay frozen throughout), one
      shared optimization for the whole batch. Every step's mask (plus the
      initial one, if ``include_initial``) is kept as a candidate; the
      per-row candidate that minimises CDCG@ke is selected (the explained
      item falls furthest after its top-ke history is removed). This is the
      behavior of the previous single-mode ``lxr_itf`` explainer.
    * ``refine_target="weights"`` — refine *with respect to the LXR model*:
      for each user individually, deep-copy the trained LXR net and finetune
      that per-user copy's *weights* with ``n_steps`` Adam steps, then per
      ``variant`` either select the CDCG@ke-best snapshot (``"best"``) or
      just the final one (``"last"``); ``variant`` is only consulted in this
      mode (ignored when ``refine_target="mask"``).

    Both modes share the mask plumbing (``_net_mask``, ``_keep_remove``), the
    shared :class:`CandidateAuditor` for per-``ke`` candidate selection under
    the configured ``selection_objective``, and the per-term counterfactual
    loss (``combined_loss`` with ``loss_pos``/``loss_neg``/``loss_l1``, each
    "ce" or "logit"). Dynamic: the selection depends on ``ke``, so
    ``explain`` is called once per ke.
    """

    name = "lxr_itf"
    supported_families = frozenset({Family.SEQUENTIAL, Family.HISTORY_VECTOR})
    required_capabilities = frozenset({Capability.SUPPORTS_EMBEDDING_INPUT})
    is_dynamic = True
    requires_training = False

    def __init__(
        self,
        recommender: BaseRecommender,
        *,
        net: torch.nn.Module,
        device: torch.device | str = "cpu",
        n_steps: int = 10,
        lr: float = 0.2,
        lambda_pos: float,
        lambda_neg: float,
        lambda_l1: float,
        include_initial: bool = True,
        eps: float = 1e-4,
        loss_pos: str = "ce",
        loss_neg: str = "ce",
        loss_l1: str = "ce",
        score_mode: str = "softmax",
        refine_target: str = "mask",
        variant: str = "best",
        selection_objective: str = "del",
    ) -> None:
        super().__init__(recommender, device=device)
        self.recommender.freeze()

        self._auditor = CandidateAuditor(
            self.recommender, build_selection_objective(selection_objective)
        )
        self._net_device = next(self.recommender.parameters()).device
        self.net = net.to(self._net_device).eval()
        for p in self.net.parameters():
            p.requires_grad_(False)
        self.n_steps = n_steps
        self.lr = lr
        self.lambda_pos = lambda_pos
        self.lambda_neg = lambda_neg
        self.lambda_l1 = lambda_l1
        self.include_initial = include_initial
        self.eps = eps
        # Terms arrive pre-resolved by the builder; base arg only validates.
        self.loss_pos, self.loss_neg, self.loss_l1 = resolve_loss_terms(
            loss_pos, loss_pos, loss_neg, loss_l1
        )
        self._loss_kwargs = {
            "loss_pos": self.loss_pos,
            "loss_neg": self.loss_neg,
            "loss_l1": self.loss_l1,
        }
        if "logit" in (self.loss_pos, self.loss_neg):
            self._loss_kwargs["score_mode"] = score_mode
        if refine_target not in ("mask", "weights"):
            raise ValueError(
                f"unknown refine_target: {refine_target!r} (expected 'mask' or 'weights')"
            )
        self.refine_target = refine_target
        # `variant` only matters for refine_target="weights" (see explain());
        # validated unconditionally since it's cheap, but silently ignored in
        # "mask" mode rather than raising, so callers don't need to omit it.
        if variant not in ("best", "last"):
            raise ValueError(f"unknown variant: {variant!r} (expected 'best' or 'last')")
        self.variant = variant
        # One-slot trajectory cache (same pattern as spinrec._cached_candidates):
        # the candidate trajectory is ke-independent and deterministic (both
        # nets frozen/eval), so it is generated once per
        # (user_ids, items_to_explain) batch and reused across the evaluator's
        # per-ke calls; only the CDCG selection re-runs per ke. Without it the
        # 4*tau generation cost is paid once per ke (K times the budget).
        self._cand_key: tuple[torch.Tensor, torch.Tensor] | None = None
        self._cand_cache = None

    def explain(self, inp: ExplainInput, *, ke: int | None = None) -> Attributions:
        assert ke is not None, "lxr_itf is dynamic and requires ke"
        if self.refine_target == "weights":
            return self._explain_refine_weights(inp, ke=ke)
        return self._explain_refine_mask(inp, ke=ke)

    def _cached_trajectory(self, inp: ExplainInput, generate):
        """Return the cached candidate trajectory for this batch, else generate it.

        Cache key is the batch's ``(user_ids, items_to_explain)`` so a new
        batch or a different explained rank recomputes, while the evaluator's
        per-``ke`` calls hit.
        """
        if (
            self._cand_key is not None
            and torch.equal(self._cand_key[0], inp.user_ids)
            and torch.equal(self._cand_key[1], inp.items_to_explain)
        ):
            assert self._cand_cache is not None
            return self._cand_cache

        out = generate()
        self._cand_key = (inp.user_ids.clone(), inp.items_to_explain.clone())
        self._cand_cache = out
        return out

    def _explain_refine_mask(self, inp: ExplainInput, *, ke: int) -> Attributions:
        """``refine_target="mask"``: optimize the mask logits, net frozen."""
        explainable = inp.explainable_mask.to(self._net_device)
        target = inp.items_to_explain.to(self._net_device)

        candidates = self._cached_trajectory(
            inp, lambda: self._optimize_mask_candidates(inp, target, explainable)
        )

        best = self._auditor.select(inp, candidates, ke)
        importance = best.masked_fill(~explainable, float("-inf"))
        return Attributions(importance=importance)

    @no_cudnn_rnn_backward
    def _optimize_mask_candidates(
        self, inp: ExplainInput, target: torch.Tensor, explainable: torch.Tensor
    ) -> list[torch.Tensor]:
        """Adam-refine the mask logits for ``n_steps``; returns every step's mask."""
        with torch.enable_grad():
            with torch.no_grad():
                m_init = self._net_mask(inp)  # [B, *]
            mask_logits = torch.logit(m_init.clamp(self.eps, 1.0 - self.eps)).detach()
            mask_logits.requires_grad_(True)
            optimizer = torch.optim.Adam([mask_logits], lr=self.lr)

            candidates: list[torch.Tensor] = []
            if self.include_initial:
                candidates.append(m_init.detach())
            for _ in range(self.n_steps):
                m = torch.sigmoid(mask_logits)
                logits_keep, logits_remove = self._keep_remove(inp, m)
                loss, _ = combined_loss(
                    logits_keep=logits_keep,
                    logits_remove=logits_remove,
                    mask=m,
                    target=target,
                    explainable_mask=explainable,
                    lambda_pos=self.lambda_pos,
                    lambda_neg=self.lambda_neg,
                    lambda_l1=self.lambda_l1,
                    **self._loss_kwargs,
                )
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                candidates.append(torch.sigmoid(mask_logits).detach())
        return candidates

    def _explain_refine_weights(self, inp: ExplainInput, *, ke: int) -> Attributions:
        """``refine_target="weights"``: per-user deep-copy + finetune the net.

        Cost: per-user weight finetuning -> batch_size x n_steps forward/backward
        passes through recommender + net. The slowest explainer in the suite.
        """
        explainable = inp.explainable_mask.to(self._net_device)
        target = inp.items_to_explain.to(self._net_device)
        batch_size = inp.batch_size
        n_candidates = self.n_steps + (1 if self.include_initial else 0)

        per_user_masks = self._cached_trajectory(
            inp, lambda: self._finetune_per_user(inp, target, explainable, batch_size)
        )

        if self.variant == "last":
            best = torch.cat([snapshots[-1] for snapshots in per_user_masks], dim=0)
        else:
            # Candidate k = the k-th snapshot of every user, stacked into a
            # batch, so the shared per-user auditor can be reused.
            candidates = [
                torch.cat(
                    [per_user_masks[user_idx][k] for user_idx in range(batch_size)], dim=0
                )
                for k in range(n_candidates)
            ]
            best = self._auditor.select(inp, candidates, ke)

        importance = best.masked_fill(~explainable, float("-inf"))
        return Attributions(importance=importance)

    @no_cudnn_rnn_backward
    def _finetune_per_user(
        self,
        inp: ExplainInput,
        target: torch.Tensor,
        explainable: torch.Tensor,
        batch_size: int,
    ) -> list[list[torch.Tensor]]:
        """Per-user deep-copy + finetune; returns every step's mask per user."""
        base_net = self.net
        n_candidates = self.n_steps + (1 if self.include_initial else 0)
        per_user_masks = []
        try:
            with torch.enable_grad():
                # Each user gets a private deep-copy of the trained LXR net,
                # deliberately overfit to that user's full history/target for
                # n_steps Adam steps (the base net is never modified). The
                # copy's mask is snapshotted before tuning and after every
                # step; those snapshots are the per-user candidates the caller
                # selects from by CDCG@ke.
                for user_idx in range(batch_size):  # which user in the batch
                    user_inp = _row(inp, user_idx)  # the single-user [1, ...] slice of the batch
                    user_net = copy.deepcopy(base_net)  # that user's private deep-copy of the LXR
                    for p in user_net.parameters():
                        p.requires_grad_(True)
                    self.net = user_net
                    optimizer = torch.optim.Adam(user_net.parameters(), lr=self.lr)

                    mask_snapshots = []
                    if self.include_initial:
                        with torch.no_grad():
                            mask_snapshots.append(self._net_mask(user_inp).detach())
                    for _ in range(self.n_steps):
                        mask = self._net_mask(user_inp)
                        logits_keep, logits_remove = self._keep_remove(user_inp, mask)
                        loss, _ = combined_loss(
                            logits_keep=logits_keep,
                            logits_remove=logits_remove,
                            mask=mask,
                            target=target[user_idx : user_idx + 1],
                            explainable_mask=explainable[user_idx : user_idx + 1],
                            lambda_pos=self.lambda_pos,
                            lambda_neg=self.lambda_neg,
                            lambda_l1=self.lambda_l1,
                            **self._loss_kwargs,
                        )
                        optimizer.zero_grad()
                        loss.backward()
                        optimizer.step()
                        with torch.no_grad():
                            mask_snapshots.append(self._net_mask(user_inp).detach())
                    assert len(mask_snapshots) == n_candidates
                    per_user_masks.append(mask_snapshots)
        finally:
            self.net = base_net
        return per_user_masks

    def _net_mask(self, inp: ExplainInput) -> torch.Tensor:
        items = inp.items_to_explain.to(self._net_device)
        if inp.family is Family.SEQUENTIAL:
            assert inp.input_ids is not None and inp.attention_mask is not None
            return self.net(
                inp.input_ids.to(self._net_device),
                inp.attention_mask.to(self._net_device),
                items,
            )
        assert inp.history is not None
        return self.net(inp.history.to(self._net_device), items)

    def _keep_remove(
        self, inp: ExplainInput, mask: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if inp.family is Family.SEQUENTIAL:
            ids = inp.input_ids.to(self._net_device)
            attn = inp.attention_mask.to(self._net_device)
            emb = _seq_embeddings(self.recommender, ids).detach()  # [B, L, H]
            keep = self.recommender.forward_from_emb(mask.unsqueeze(-1) * emb, attn)
            remove = self.recommender.forward_from_emb((1.0 - mask).unsqueeze(-1) * emb, attn)
            return (
                self.recommender.gather_last_hidden(keep, attn),
                self.recommender.gather_last_hidden(remove, attn),
            )
        history = inp.history.to(self._net_device)
        return self.recommender(mask * history), self.recommender((1.0 - mask) * history)


@register_explainer("lxr_itf")
def _build_lxr_itf(
    recommender: BaseRecommender,
    params: dict,
    device: torch.device,
) -> LXRITFExplainer:
    # refine_target selects which of the two ITF strategies runs (see the
    # class docstring). n_steps/lr and the counterfactual lambdas are the
    # same for both modes: n_steps=10, lr=0.2, and lambdas are always the
    # LXR training's own learned values (checkpoint cfg) — never yaml.
    refine_target = params.get("refine_target", "mask")
    if refine_target not in ("mask", "weights"):
        raise ValueError(
            f"unknown refine_target: {refine_target!r} (expected 'mask' or 'weights')"
        )

    checkpoint_path = params.get("checkpoint_path")
    wandb_path = params.get("wandb_path")
    ckpt = load_lxr_checkpoint(
        checkpoint_path=checkpoint_path, wandb_path=wandb_path, device=device
    )
    ckpt_cfg = ckpt.get("cfg", {})
    net = build_lxr_net(recommender, **_arch_kwargs(ckpt_cfg.get("arch", {})))
    net.load_state_dict(ckpt["state_dict"])

    # Fetch one lambda from the checkpoint's saved training cfg; hard-error if
    # missing — lxr_itf never falls back to yaml lambda values.
    def _lambda(key: str) -> float:
        learned = ckpt_cfg.get(key)
        if learned is None:
            raise ValueError(
                f"{key!r} not found in checkpoint cfg; lxr_itf always uses the "
                f"LXR training's own lambdas — retrain/regenerate the checkpoint"
            )
        return learned

    score_mode = infer_score_mode(recommender)

    # Per-term variant, term key first then the base `loss` knob at each level.
    # Mask mode refines with the SAME variants the checkpoint was trained with
    # (old checkpoints only carry "loss") -> fall back to yaml params, then "ce".
    def _term(key: str) -> str:
        if refine_target == "mask":
            return (
                ckpt_cfg.get(key) or ckpt_cfg.get("loss") or params.get(key)
                or params.get("loss") or "ce"
            )
        return (
            params.get(key) or params.get("loss") or ckpt_cfg.get(key)
            or ckpt_cfg.get("loss") or "logit"
        )

    loss_pos, loss_neg, loss_l1 = _term("loss_pos"), _term("loss_neg"), _term("loss_l1")

    print(
        f"[lxr_itf] refine_target={refine_target} "
        f"loss=pos:{loss_pos}/neg:{loss_neg}/l1:{loss_l1} score_mode={score_mode}"
    )

    return LXRITFExplainer(
        recommender,
        net=net,
        device=device,
        # Explicit None-check (not `or`) so yaml's shipped `null` falls through
        # to the default while an explicit n_steps: 0 (no refinement, pure LXR
        # mask through the ITF selection path) is respected.
        n_steps=10 if params.get("n_steps") is None else params.get("n_steps"),
        lr=params.get("lr") or 0.2,
        lambda_pos=_lambda("lambda_pos"),
        lambda_neg=_lambda("lambda_neg"),
        lambda_l1=_lambda("lambda_l1"),
        include_initial=params.get("include_initial", True),
        loss_pos=loss_pos,
        loss_neg=loss_neg,
        loss_l1=loss_l1,
        score_mode=score_mode,
        refine_target=refine_target,
        variant=params.get("variant", "best"),
        selection_objective=params.get("selection_objective", "del"),
    )


__all__ = ["LXRITFExplainer"]
