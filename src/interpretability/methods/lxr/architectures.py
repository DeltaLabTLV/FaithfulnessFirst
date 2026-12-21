from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.capabilities import Family
from src.datasets.tokenizer import PAD_IDX
from src.recommenders.base import BaseRecommender


class LxrSequentialNet(nn.Module):
    """Transformer LXR explainer net for sequential recommenders (LXSR ``LxsrSA``).

    Reads the user's token sequence with its own (recommender-initialised) item
    embedding + a trainable position embedding, runs a TransformerEncoder, and a
    gate head emits a per-position importance ``m in (0, 1)``. The mask is
    conditioned on the explained item by appending it as one extra token and then
    dropping that slot — so the same history yields different masks for different
    targets.

    The net only *computes* the mask; the counterfactual forward multiplies it
    against the recommender's own embeddings (``forward_from_emb``).
    """

    def __init__(
        self,
        recommender: BaseRecommender,
        *,
        n_head: int,
        num_layers: int,
        dropout: float,
        freeze_item_embedding: bool = True,
    ) -> None:
        super().__init__()
        item_embedding: nn.Embedding = recommender.embedding_layer()  # type: ignore[assignment]
        self.d_model = item_embedding.embedding_dim
        self.padding_idx = item_embedding.padding_idx if item_embedding.padding_idx is not None else PAD_IDX
        max_seq_length = int(getattr(recommender, "max_seq_length", 200))

        self.embedding = nn.Embedding.from_pretrained(
            item_embedding.weight.detach().clone(),
            freeze=freeze_item_embedding,
            padding_idx=self.padding_idx,
        )
        self.pos_embedding = nn.Embedding(
            max_seq_length + 10, self.d_model, padding_idx=self.padding_idx
        )
        self.norm_embedding = nn.LayerNorm(self.d_model)
        self.dropout_embedding = nn.Dropout(dropout)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=self.d_model,
            nhead=n_head,
            dim_feedforward=self.d_model * 4,
            dropout=dropout,
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers)
        self.gate = nn.Sequential(
            nn.Linear(self.d_model, self.d_model),
            nn.ReLU(),
            nn.Linear(self.d_model, 1),
        )
        nn.init.normal_(self.pos_embedding.weight, mean=0.0, std=0.02)

    def _embed(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        # input_ids [B, L] -> [B, L, H]; reverse positions (item to explain always at position = 1)
        batch, seq_len = input_ids.shape
        tok = self.embedding(input_ids) * math.sqrt(self.d_model)
        positions = (
            torch.arange(1, seq_len + 1, device=input_ids.device)
            .flip(0)
            .unsqueeze(0)
            .expand(batch, -1)
        )
        pos = self.pos_embedding(positions) * attention_mask.unsqueeze(-1).float()
        return tok + pos

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        items_to_explain: torch.Tensor,
    ) -> torch.Tensor:
        """input_ids [B, L], attention_mask [B, L], items_to_explain [B] -> mask [B, L].
        items_to_explain is the item that the user wants to explain (item_id)
        """
        ids = torch.cat((input_ids, items_to_explain.unsqueeze(1)), dim=1)  # [B, L+1]
        attn = torch.cat(
            (attention_mask, torch.ones_like(attention_mask[:, :1])), dim=1
        ).long()
        x = self._embed(ids, attn)
        x = self.dropout_embedding(self.norm_embedding(x))
        encoded = self.encoder(x, src_key_padding_mask=(attn == 0))  # [B, L+1, H]
        m = torch.sigmoid(self.gate(encoded).squeeze(-1))  # [B, L+1]
        m = m[:, :-1]  # drop the appended item slot -> [B, L]
        return m * attention_mask.float()


class LxrHistoryNet(nn.Module):
    """MLP LXR explainer net for history-vector recommenders (original LXR).

    Projects the multi-hot history and the explained item's one-hot into a shared
    space, then a bottleneck emits a per-catalog-item importance ``m in (0, 1)``.
    Self-contained — needs nothing from the recommender's internals.
    """

    def __init__(self, *, vocab_dim: int, expl_dim: int, dropout: float) -> None:
        super().__init__()
        self.vocab_dim = vocab_dim
        self.users_fc = nn.Linear(vocab_dim, expl_dim)
        self.items_fc = nn.Linear(vocab_dim, expl_dim)
        self.input_dropout = nn.Dropout(dropout)
        self.bottleneck = nn.Sequential(
            nn.Tanh(),
            nn.Linear(2 * expl_dim, expl_dim),
            nn.Tanh(),
            nn.Linear(expl_dim, vocab_dim),
        )

    def forward(self, history: torch.Tensor, items_to_explain: torch.Tensor) -> torch.Tensor:
        """history [B, V], items_to_explain [B] -> mask [B, V] (V = num_items+1)."""
        item_onehot = F.one_hot(items_to_explain, num_classes=self.vocab_dim).float()  # [B, V]
        u = self.users_fc(self.input_dropout(history.float()))  # [B, expl_dim]
        i = self.items_fc(item_onehot)  # [B, expl_dim]
        scores = self.bottleneck(torch.cat((u, i), dim=-1))  # [B, V]
        return torch.sigmoid(scores)


def build_lxr_net(
    recommender: BaseRecommender,
    *,
    n_head: int = 2,
    num_layers: int = 2,
    dropout: float = 0.1,
    freeze_item_embedding: bool = True,
    expl_dim: int = 128,
) -> nn.Module:
    """Construct the family-appropriate LXR net (transformer for SEQUENTIAL, MLP for HV).

    The arch kwargs that do not apply to the chosen family are ignored, so the
    same saved ``cfg`` dict round-trips through both branches.
    """
    if recommender.family is Family.SEQUENTIAL:
        return LxrSequentialNet(
            recommender,
            n_head=n_head,
            num_layers=num_layers,
            dropout=dropout,
            freeze_item_embedding=freeze_item_embedding,
        )
    return LxrHistoryNet(
        vocab_dim=recommender.num_items + 1, expl_dim=expl_dim, dropout=dropout
    )


__all__ = ["LxrSequentialNet", "LxrHistoryNet", "build_lxr_net"]
