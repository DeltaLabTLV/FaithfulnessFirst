from __future__ import annotations

from typing import Any, ClassVar

import torch
import torch.nn as nn

from src.capabilities import Capability


class _CapabilityMixin:
    """Internal marker base. Subclasses set _mixin_capabilities to the
    capability flags they contribute when inherited.

    Each mixin pairs a capability with the hook methods that capability
    implies. Inheriting a mixin auto-merges its flags into the recommender's
    capabilities frozenset (see BaseRecommender.__init_subclass__), so a
    model's capability declaration lives in one place — the inheritance edge.

    Composition over deep inheritance: GRU4Rec inherits EmbeddingInputMixin
    only; SASRec inherits both; MLP inherits EmbeddingInputMixin only. A
    model never inherits attention code it can't use.
    """

    _mixin_capabilities: ClassVar[frozenset[Capability]] = frozenset()


class EmbeddingInputMixin(_CapabilityMixin):
    """Contributes SUPPORTS_EMBEDDING_INPUT.

    forward_from_emb is the canonical entry point for gradient / IG / LXR-style
    explainers — sequential models route around the token-embedding lookup;
    history-vector models treat the multi-hot input as the embedding directly.

    embedding_layer returns the item-embedding nn.Module so explainers can
    read or replace its weights. MLP / VAE may return their first nn.Linear.
    """

    _mixin_capabilities = frozenset({Capability.SUPPORTS_EMBEDDING_INPUT})

    def forward_from_emb(self, *args: Any, **kwargs: Any) -> torch.Tensor:
        return self(*args, **kwargs)  # type: ignore[misc]

    def embedding_layer(self) -> nn.Module:
        raise NotImplementedError(
            f"{type(self).__name__} inherits EmbeddingInputMixin but did not "
            "implement embedding_layer()"
        )


class AttentionMixin(_CapabilityMixin):
    """Contributes SUPPORTS_ATTENTION.

    attention_weights returns per-head attention maps from the most recent
    forward pass. Capturing the weights requires forward hooks on the
    nn.TransformerEncoderLayer; Phase-1 leaves the default raising and
    Phase-2's attention explainers wire the capture logic per model.
    """

    _mixin_capabilities = frozenset({Capability.SUPPORTS_ATTENTION})

    def attention_weights(self) -> torch.Tensor:
        raise NotImplementedError(
            f"{type(self).__name__} inherits AttentionMixin but did not "
            "implement attention_weights() (Phase-2 will wire forward hooks)"
        )


__all__ = ["AttentionMixin", "EmbeddingInputMixin"]
