from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.capabilities import Capability
from src.config.schemas import RecommenderCfg
from src.recommenders.factory import register_recommender
from src.recommenders.history_vector.base import BaseHistoryVectorRecommender
from src.recommenders.losses import multinomial_elbo
from src.recommenders.mixins import EmbeddingInputMixin


class VAE(BaseHistoryVectorRecommender, EmbeddingInputMixin):
    """Mult-VAE for history-vector inputs (Liang et al., 2018).

    Encoder produces ``(mu, logvar)`` of a Gaussian latent posterior;
    sampling is reparameterized during training and replaced with ``mu``
    at eval. Decoder maps the latent to per-item logits. Trained with
    the multinomial ELBO: reconstruction (negative log-softmax weighted
    by the user's interaction set) plus ``kl_weight`` × KL divergence.

    Architecture matches SPINREC2: variable-depth encoder built from
    ``encoder_dims`` (e.g. ``[600, 200]``). The last encoder layer outputs
    ``2 × latent_dim`` and is sliced into ``mu`` / ``logvar`` — matching
    the original Mult-VAE enc_dims structure. Decoder is the symmetric
    mirror of the encoder.

    Exposes ``SUPPORTS_HIDDEN_STATES`` — the latent ``mu`` is stashed on
    the model after each forward so the ELBO term in ``calculate_loss``
    (and Phase-2 explainers) can read it without changing the public
    interface.
    """

    capabilities = frozenset({Capability.SUPPORTS_HIDDEN_STATES})
    score_activation = "softmax"

    def __init__(
        self,
        *,
        num_items: int,
        encoder_dims: list[int],
        dropout: float,
        kl_weight: float = 0.2,
        total_anneal_steps: int = 200000,
    ) -> None:
        super().__init__(num_items=num_items)
        self.latent_dim = encoder_dims[-1]
        self.kl_weight = kl_weight
        self.total_anneal_steps = total_anneal_steps
        self._global_step: int = 0
        self.dropout = dropout

        # Variable-depth encoder: input → [hidden layers with ReLU] → last layer doubled
        # (no activation). Last layer output is sliced into mu / logvar halves.
        full_enc = [self.input_dim] + encoder_dims
        self.encoder = nn.ModuleList()
        for i, (d_in, d_out) in enumerate(zip(full_enc[:-1], full_enc[1:])):
            is_last = (i == len(full_enc) - 2)
            self.encoder.append(nn.Linear(d_in, d_out * 2 if is_last else d_out))
            if not is_last:
                self.encoder.append(nn.ReLU())

        # Symmetric decoder: mirrors encoder_dims in reverse.
        dec_dims = [self.latent_dim] + list(reversed(encoder_dims[:-1])) + [self.input_dim]
        self.decoder = nn.ModuleList()
        for i, (d_in, d_out) in enumerate(zip(dec_dims[:-1], dec_dims[1:])):
            self.decoder.append(nn.Linear(d_in, d_out))
            if i < len(dec_dims) - 2:
                self.decoder.append(nn.ReLU())

        # Filled by every forward; the ELBO term in calculate_loss reads them.
        self.last_mu: torch.Tensor | None = None
        self.last_logvar: torch.Tensor | None = None

    def forward(self, history: torch.Tensor) -> torch.Tensor:
        h = F.dropout(F.normalize(history, dim=-1), p=self.dropout, training=self.training)
        for layer in self.encoder:
            h = layer(h)
        # Slice doubled last-layer output into mu / logvar halves.
        mu = h[:, :self.latent_dim]
        logvar = h[:, self.latent_dim:]
        self.last_mu = mu
        self.last_logvar = logvar
        if self.training:
            std = torch.exp(0.5 * logvar)
            # Small-noise reparameterization (std=0.01) matching original Mult-VAE
            # implementation — keeps z ≈ mu during training so the model behaves
            # more like a regularized AE, which empirically outperforms full VAE
            # noise for collaborative filtering.
            eps = torch.zeros_like(std).normal_(mean=0, std=0.01)
            z = mu + eps * std
        else:
            z = mu
        logits = z
        for layer in self.decoder:
            logits = layer(logits)
        return logits

    def embedding_layer(self) -> nn.Module:
        """First encoder Linear — analog of the item-embedding matrix."""
        return self.encoder[0]

    def calculate_loss(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        history = batch["history"]
        logits = self.forward(history)
        assert self.last_mu is not None and self.last_logvar is not None
        if self.total_anneal_steps > 0:
            effective_kl = min(self.kl_weight, self.kl_weight * self._global_step / self.total_anneal_steps)
        else:
            effective_kl = self.kl_weight
        self._global_step += 1
        return multinomial_elbo(
            logits, history, self.last_mu, self.last_logvar, kl_weight=effective_kl
        )


@register_recommender("vae")
def _build_vae(cfg: RecommenderCfg, num_items: int) -> VAE:
    # encoder_dims takes priority. Fall back to building from hidden_dim + latent_dim
    # for backward compatibility with configs that don't set encoder_dims.
    if cfg.encoder_dims is not None:
        encoder_dims = list(cfg.encoder_dims)
    else:
        latent = max(8, cfg.hidden_dim // 4) if cfg.latent_dim is None else cfg.latent_dim
        encoder_dims = [cfg.hidden_dim, latent]
    kwargs: dict = {}
    if cfg.kl_weight is not None:
        kwargs["kl_weight"] = cfg.kl_weight
    if cfg.total_anneal_steps is not None:
        kwargs["total_anneal_steps"] = cfg.total_anneal_steps
    return VAE(
        num_items=num_items,
        encoder_dims=encoder_dims,
        dropout=cfg.dropout,
        **kwargs,
    )


__all__ = ["VAE"]
