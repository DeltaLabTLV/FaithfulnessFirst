from __future__ import annotations

import torch
import torch.nn.functional as F

from src.recommenders.base import BaseRecommender

_TERM_VARIANTS = ("ce", "logit")

_SQUASH = {
    "sigmoid": lambda logits, rows, t: torch.sigmoid(logits[rows, t]),
    "softmax": lambda logits, rows, t: F.softmax(logits, dim=-1)[rows, t],
}


def infer_score_mode(recommender: BaseRecommender) -> str:
    """Read the squash turning the recommender's raw logits into a probability.

    Every recommender's forward() emits raw logits (family contract); the
    model itself declares its probability semantics via the class-level
    ``score_activation`` attribute (see :class:`BaseRecommender`).
    """
    mode = getattr(recommender, "score_activation", None)
    if mode not in _SQUASH:
        raise ValueError(
            f"recommender {recommender.model_type!r} declares "
            f"score_activation={mode!r}; expected one of {sorted(_SQUASH)}"
        )
    return mode


def resolve_loss_terms(
    base: str,
    loss_pos: str | None,
    loss_neg: str | None,
    loss_l1: str | None,
) -> tuple[str, str, str]:
    """Per-term loss variants: each term's explicit value if set, else ``base``."""
    resolved = tuple(term if term is not None else base for term in (loss_pos, loss_neg, loss_l1))
    for name, variant in zip(("loss_pos", "loss_neg", "loss_l1"), resolved):
        if variant not in _TERM_VARIANTS:
            raise ValueError(f"unknown {name}: {variant!r} (expected 'ce' or 'logit')")
    return resolved


def _squash(logits: torch.Tensor, target: torch.Tensor, score_mode: str) -> torch.Tensor:
    """Target-item probability from the recommender's raw logits.

    ``score_mode`` must match the frozen recommender's probability semantics
    ("sigmoid": MLP / NCF, "softmax": VAE / sequential models); forward()
    always emits raw logits.
    """
    if score_mode not in _SQUASH:
        raise ValueError(f"unknown score_mode: {score_mode!r}")
    rows = torch.arange(target.size(0), device=target.device)
    return _SQUASH[score_mode](logits, rows, target)


def _pos_term(logits_keep, target, variant, score_mode, eps):
    """Keep-side term: reward masks whose kept input preserves the target."""
    if variant == "ce":
        return F.cross_entropy(logits_keep, target)
    return -torch.log(_squash(logits_keep, target, score_mode) + eps).mean()


def _neg_term(logits_remove, target, variant, score_mode, eps):
    """Remove-side term: reward masks whose removed input destroys the target."""
    if variant == "ce":
        p_target = F.softmax(logits_remove, dim=-1).gather(1, target.unsqueeze(1)).squeeze(1)
        return -torch.log(1.0 - p_target + eps).mean()
    return torch.log(_squash(logits_remove, target, score_mode) + eps).mean()


def _l1_term(mask, explainable_mask, variant):
    """Sparsity term: "ce" = history-size-normalized mean, "logit" = plain masked mean."""
    if variant == "ce":
        expl = explainable_mask.to(mask.dtype)
        return ((mask * expl).sum(dim=1) / expl.sum(dim=1).clamp(min=1.0)).mean()
    expl = explainable_mask.to(torch.bool)
    return mask[expl].mean() if expl.any() else mask.sum() * 0.0


def combined_loss(
    *,
    logits_keep: torch.Tensor,
    logits_remove: torch.Tensor,
    mask: torch.Tensor,
    target: torch.Tensor,
    explainable_mask: torch.Tensor,
    lambda_pos: float,
    lambda_neg: float,
    lambda_l1: float,
    loss_pos: str = "ce",
    loss_neg: str = "ce",
    loss_l1: str = "ce",
    score_mode: str | None = None,
    eps: float = 1e-8,
) -> tuple[torch.Tensor, dict[str, float]]:
    """LXR counterfactual objective with an independently selectable variant per term.

    Variant names refer to which original objective each term formula comes
    from: "ce" = the full-catalog cross-entropy form, "logit" = the
    paper-faithful target-score form. For l1, "ce" = history-size-normalized
    mean, "logit" = plain masked mean. ``score_mode`` is required whenever
    ``loss_pos`` or ``loss_neg`` is "logit" (see :func:`_squash`).
    """
    for name, variant in (("loss_pos", loss_pos), ("loss_neg", loss_neg), ("loss_l1", loss_l1)):
        if variant not in _TERM_VARIANTS:
            raise ValueError(f"unknown {name}: {variant!r} (expected 'ce' or 'logit')")
    if score_mode is None and "logit" in (loss_pos, loss_neg):
        raise ValueError("score_mode is required when loss_pos or loss_neg is 'logit'")

    pos = _pos_term(logits_keep, target, loss_pos, score_mode, eps)
    neg = _neg_term(logits_remove, target, loss_neg, score_mode, eps)
    l1 = _l1_term(mask, explainable_mask, loss_l1)
    total = lambda_pos * pos + lambda_neg * neg + lambda_l1 * l1
    components = {
        "pos": float(pos.detach()),
        "neg": float(neg.detach()),
        "l1": float(l1.detach()),
        "total": float(total.detach()),
    }
    return total, components


__all__ = ["infer_score_mode", "resolve_loss_terms", "combined_loss"]
