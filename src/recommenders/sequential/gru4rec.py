"""GRU4Rec — Session-based Recommendation with RNNs (Hidasi et al., 2016).

GRU stack over the user's item sequence. No positional encoding (the
recurrence is the positional signal), no attention. Output shape is the
same as the transformer family: ``[B, seq_len, vocab_size]``, so
``BaseSequentialRecommender.calculate_loss`` /
``full_sort_predict`` work as-is.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from src.capabilities import Capability
from src.config.schemas import RecommenderCfg
from src.datasets.tokenizer import PAD_IDX
from src.recommenders.factory import register_recommender
from src.recommenders.mixins import EmbeddingInputMixin
from src.recommenders.sequential.base import BaseSequentialRecommender


class GRU4Rec(BaseSequentialRecommender, EmbeddingInputMixin):
    # GRU4Rec has GRADIENT and EMBEDDING_INPUT only.
    # (Inherits family=SEQUENTIAL from BaseSequentialRecommender;
    # SUPPORTS_EMBEDDING_INPUT from EmbeddingInputMixin.)
    capabilities = frozenset({Capability.SUPPORTS_GRADIENT})

    def __init__(
        self,
        *,
        num_items: int,
        hidden_dim: int,
        num_layers: int,
        dropout: float,
        label_smoothing: float = BaseSequentialRecommender.DEFAULT_LABEL_SMOOTHING,
    ) -> None:
        super().__init__(num_items=num_items, label_smoothing=label_smoothing)
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers

        # vocab_size is a derived property on BaseSequentialRecommender.
        self.embedding = nn.Embedding(self.vocab_size, hidden_dim, padding_idx=PAD_IDX)
        self.emb_dropout = nn.Dropout(dropout)
        self.gru = nn.GRU(
            input_size=hidden_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.fc_out = nn.Linear(hidden_dim, self.vocab_size, bias=True)
        self.fc_out.weight = self.embedding.weight  # tied

        self._init_weights()
        self._register_padding_grad_hook()

    def _init_weights(self) -> None:
        nn.init.normal_(self.embedding.weight, mean=0.0, std=0.02)
        with torch.no_grad():
            self.embedding.weight[PAD_IDX].fill_(0)
        for name, p in self.gru.named_parameters():
            if "weight_ih" in name:
                nn.init.xavier_uniform_(p)
            elif "weight_hh" in name:
                nn.init.orthogonal_(p)
            elif "bias" in name:
                nn.init.zeros_(p)
        if self.fc_out.bias is not None:
            nn.init.zeros_(self.fc_out.bias)

    def _register_padding_grad_hook(self) -> None:
        def _zero_pad(grad: torch.Tensor) -> torch.Tensor:
            if grad is None:
                return grad
            grad = grad.clone()
            grad[PAD_IDX].fill_(0)
            return grad

        self.embedding.weight.register_hook(_zero_pad)

    def embedding_layer(self) -> nn.Embedding:
        return self.embedding

    def forward_from_emb(
        self,
        embeddings: torch.Tensor,
        attention_mask: torch.Tensor,  # noqa: ARG002 (GRU has no masking; PAD rows are zero)
    ) -> torch.Tensor:
        x = self.emb_dropout(embeddings)
        hidden, _ = self.gru(x)
        return self.fc_out(hidden)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        return self.forward_from_emb(self.embedding(input_ids), attention_mask)


@register_recommender("gru4rec")
def _build_gru4rec(cfg: RecommenderCfg, num_items: int) -> GRU4Rec:
    assert cfg.num_layers is not None
    smoothing = (
        {} if cfg.label_smoothing is None else {"label_smoothing": cfg.label_smoothing}
    )
    return GRU4Rec(
        num_items=num_items,
        hidden_dim=cfg.hidden_dim,
        num_layers=cfg.num_layers,
        dropout=cfg.dropout,
        **smoothing,
    )


__all__ = ["GRU4Rec"]
