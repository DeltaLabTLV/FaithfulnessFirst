from __future__ import annotations

import math

import torch
import torch.nn as nn

from src.capabilities import Capability
from src.datasets.tokenizer import PAD_IDX
from src.recommenders.mixins import AttentionMixin, EmbeddingInputMixin
from src.recommenders.sequential.base import BaseSequentialRecommender


class BaseTransformerRecommender(BaseSequentialRecommender, EmbeddingInputMixin, AttentionMixin):
    """Shared transformer backbone for SASRec and BERT4Rec.

    Embedding + reverse positional encoding + nn.TransformerEncoder shell with
    a tied output projection (fc_out shares weights with the token embedding).
    Concrete subclasses override forward_from_emb to apply their attention
    mask: SASRec is causal, BERT4Rec is bidirectional.

    Inherits EmbeddingInputMixin and AttentionMixin, so capabilities include
    SUPPORTS_EMBEDDING_INPUT and SUPPORTS_ATTENTION; embedding_layer returns
    the nn.Embedding. Subclasses add CAUSAL_ATTENTION (SASRec) or
    HAS_MASK_TOKEN (BERT4Rec).
    """

    capabilities = frozenset(
        {Capability.SUPPORTS_GRADIENT, Capability.HAS_POSITIONAL_ENCODING}
    )

    def __init__(
        self,
        *,
        num_items: int,
        hidden_dim: int,
        num_heads: int,
        num_layers: int,
        max_seq_length: int,
        dropout: float,
        attention_dropout: float = 0.1,
        layer_norm_eps: float = 1e-5,
        label_smoothing: float = BaseSequentialRecommender.DEFAULT_LABEL_SMOOTHING,
    ) -> None:
        super().__init__(num_items=num_items, label_smoothing=label_smoothing)
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        self.num_layers = num_layers
        self.max_seq_length = max_seq_length

        self.embedding = nn.Embedding(self.vocab_size, hidden_dim, padding_idx=PAD_IDX)
        self.pos_embedding = nn.Embedding(max_seq_length + 1, hidden_dim, padding_idx=PAD_IDX)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=num_heads,
            dim_feedforward=hidden_dim * 4,
            dropout=attention_dropout,
            batch_first=False,
            norm_first=True,
        )
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers)
        self.dropout = nn.Dropout(dropout)
        self.layernorm = nn.LayerNorm(hidden_dim, eps=layer_norm_eps)

        self.fc_out = nn.Linear(hidden_dim, self.vocab_size, bias=True)
        self.fc_out.weight = self.embedding.weight

        self._init_weights()
        self._register_padding_grad_hook()

    def _init_weights(self) -> None:
        nn.init.normal_(self.embedding.weight, mean=0.0, std=0.02)
        nn.init.normal_(self.pos_embedding.weight, mean=0.0, std=0.02)
        with torch.no_grad():
            self.embedding.weight[PAD_IDX].fill_(0)
            self.pos_embedding.weight[PAD_IDX].fill_(0)
        nn.init.ones_(self.layernorm.weight)
        nn.init.zeros_(self.layernorm.bias)
        if self.fc_out.bias is not None:
            nn.init.zeros_(self.fc_out.bias)
        for name, p in self.transformer_encoder.named_parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)
            elif "bias" in name:
                nn.init.zeros_(p)
            elif "norm" in name and "weight" in name:
                nn.init.ones_(p)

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

    def embed_tokens(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Token embedding scaled by sqrt(hidden_dim) — Transformer convention."""
        return self.embedding(input_ids) * math.sqrt(self.hidden_dim)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        return self.forward_from_emb(self.embed_tokens(input_ids), attention_mask)

    def _encode(
        self,
        embeddings: torch.Tensor,
        attention_mask: torch.Tensor,
        *,
        causal: bool,
    ) -> torch.Tensor:
        """Shared encoder pass: reverse positions, layernorm, transformer, fc_out."""
        batch_size, seq_len, _ = embeddings.shape
        positions = (
            torch.arange(1, seq_len + 1, device=embeddings.device)
            .flip(0)
            .unsqueeze(0)
            .expand(batch_size, -1)
        )
        x = embeddings + self.pos_embedding(positions)
        x = self.layernorm(x)
        x = self.dropout(x)

        x = x.transpose(0, 1)
        mask = None
        if causal:
            mask = torch.triu(
                torch.ones(seq_len, seq_len, device=embeddings.device), diagonal=1
            ).bool()
        x = self.transformer_encoder(
            x,
            mask=mask,
            src_key_padding_mask=(attention_mask == 0),
        )
        x = x.transpose(0, 1)
        return self.fc_out(x)


__all__ = ["BaseTransformerRecommender"]
