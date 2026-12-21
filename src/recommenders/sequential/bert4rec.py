"""BERT4Rec — Sequential Recommendation with BERT (Sun et al., 2019).

Bidirectional self-attention. Trained with the masked-language-modeling
objective (see :func:`mlm_collate_fn`). Vocabulary has an extra ``[MASK]``
token at id ``num_items + 1``.
"""

from __future__ import annotations

import torch

from src.capabilities import Capability
from src.config.schemas import RecommenderCfg
from src.recommenders.factory import register_recommender
from src.recommenders.sequential.base_transformer import BaseTransformerRecommender


class BERT4Rec(BaseTransformerRecommender):
    capabilities = frozenset({Capability.HAS_MASK_TOKEN})

    def forward_from_emb(
        self,
        embeddings: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Encode with bidirectional attention (no causal mask)."""
        return self._encode(embeddings, attention_mask, causal=False)


@register_recommender("bert4rec")
def _build_bert4rec(cfg: RecommenderCfg, num_items: int) -> BERT4Rec:
    assert cfg.num_layers is not None
    assert cfg.num_heads is not None
    assert cfg.max_seq_len is not None
    smoothing = (
        {} if cfg.label_smoothing is None else {"label_smoothing": cfg.label_smoothing}
    )
    return BERT4Rec(
        num_items=num_items,
        hidden_dim=cfg.hidden_dim,
        num_heads=cfg.num_heads,
        num_layers=cfg.num_layers,
        max_seq_length=cfg.max_seq_len,
        dropout=cfg.dropout,
        **smoothing,
    )


__all__ = ["BERT4Rec"]
