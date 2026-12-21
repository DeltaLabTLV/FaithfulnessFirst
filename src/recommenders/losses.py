from __future__ import annotations

import torch
import torch.nn.functional as F


def _sample_pop_neg(
    scores: torch.Tensor,
    target: torch.Tensor,
    history: torch.Tensor,
    pop: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """ ``sample_indices`` negative sampling, gathered against ``scores``.

    Returns ``(pos, neg)`` — the target score and one popularity-sampled
    negative score per user, both ``[B]``. The negative pool is unseen items
    only (``history < 0.5``) with the target excluded; one item is drawn per
    user ``∝`` ``pop`` (``probs = pop[zero_idx] / sum``).

    ``scores`` may be  sigmoid probs (MSE) — the sampler is
    agnostic; only the column indices it gathers matter.

    Shapes: scores [B, V], target [B], history [B, V], pop [V].
    """
    pos = scores.gather(1, target.unsqueeze(1)).squeeze(1)  # [B]
    weights = pop.unsqueeze(0) * (history < 0.5).to(pop.dtype)  # [B, V]
    weights.scatter_(1, target.unsqueeze(1), 0.0)
    weights = weights / weights.sum(dim=1, keepdim=True).clamp(min=1e-12)
    neg_idx = torch.multinomial(weights, 1).squeeze(1)  # [B]
    neg = scores.gather(1, neg_idx.unsqueeze(1)).squeeze(1)  # [B]
    return pos, neg


def sampled_pop_mse(
    scores: torch.Tensor,
    target: torch.Tensor,
    history: torch.Tensor,
    pop: torch.Tensor,
    *,
    beta: float,
) -> torch.Tensor:
    """ loss: MSE on 1 positive + 1 popularity-sampled negative.

        pos_loss = mean((1 - σ_pos) ** 2)   # regress positive prob → 1
        neg_loss = mean(σ_neg ** 2)         # regress sampled negative prob → 0
        loss     = pos_loss + beta * neg_loss

    Shapes: scores [B, V] in [0, 1], target [B], history [B, V], pop [V].
    """
    pos, neg = _sample_pop_neg(scores, target, history, pop)
    return ((1.0 - pos) ** 2).mean() + beta * (neg ** 2).mean()


def multinomial_elbo(
    logits: torch.Tensor,
    history: torch.Tensor,
    mu: torch.Tensor,
    logvar: torch.Tensor,
    *,
    kl_weight: float,
) -> torch.Tensor:
    """Mult-VAE ELBO: -log p(x|z) + kl_weight * KL(q(z|x) || N(0, I))."""
    log_softmax = F.log_softmax(logits, dim=-1)
    recon_loss = -(log_softmax * history).sum(dim=-1).mean()
    kl_loss = -0.5 * (1 + logvar - mu.pow(2) - logvar.exp()).sum(dim=-1).mean()
    return recon_loss + kl_weight * kl_loss


__all__ = [
    "multinomial_elbo",
    "sampled_pop_mse",
]
