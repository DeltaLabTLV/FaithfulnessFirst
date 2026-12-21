from __future__ import annotations

import torch

from src.capabilities import Capability
from src.config.schemas import RecommenderCfg
from src.recommenders.factory import register_recommender
from src.recommenders.sequential.base_transformer import BaseTransformerRecommender


class SASRec(BaseTransformerRecommender):
    """SASRec — Self-Attentive Sequential Recommendation (Kang & McAuley, 2018).

    Causal self-attention over the user's item sequence; logits at position t
    predict the item at t+1. Output is [B, L, V]; full_sort_predict on the
    sequential base handles last-position slicing for eval.
    """

    capabilities = frozenset({Capability.CAUSAL_ATTENTION})

    def forward_from_emb(
        self,
        embeddings: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        return self._encode(embeddings, attention_mask, causal=True)


@register_recommender("sasrec")
def _build_sasrec(cfg: RecommenderCfg, num_items: int) -> SASRec:
    assert cfg.num_layers is not None
    assert cfg.num_heads is not None
    assert cfg.max_seq_len is not None
    smoothing = (
        {} if cfg.label_smoothing is None else {"label_smoothing": cfg.label_smoothing}
    )
    return SASRec(
        num_items=num_items,
        hidden_dim=cfg.hidden_dim,
        num_heads=cfg.num_heads,
        num_layers=cfg.num_layers,
        max_seq_length=cfg.max_seq_len,
        dropout=cfg.dropout,
        **smoothing,
    )


__all__ = ["SASRec"]
