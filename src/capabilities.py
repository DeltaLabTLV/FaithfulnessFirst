from __future__ import annotations

from enum import Enum, unique


@unique
class Family(str, Enum):
    """The class of recommender, defined by the shape of its input.

    Attributes:
        SEQUENTIAL: Takes an ordered token sequence ``[B, seq_len]`` of item ids
            plus an attention mask. Examples: SASRec, BERT4Rec, GRU4Rec.
        HISTORY_VECTOR: Takes a multi-hot vector ``[B, num_items]`` over the
            item catalog (1 where the user interacted, 0 otherwise). Examples:
            MLP, VAE, NCF.
    """

    SEQUENTIAL = "sequential"
    HISTORY_VECTOR = "history_vector"


@unique
class Capability(str, Enum):
    """Structural capabilities a recommender may expose.

    Explainers declare which capabilities they require; the framework fails
    fast at construction if a required capability is missing.
    """

    #: ``forward`` is fully differentiable end-to-end (true for all PyTorch
    #: recommenders here; included for explicitness so an explainer can declare
    #: gradient dependence as a hard requirement).
    SUPPORTS_GRADIENT = "supports_gradient"

    #: Model can return attention weights from its forward pass (SASRec,
    #: BERT4Rec). GRU4Rec, MLP, VAE, NCF do not have attention.
    SUPPORTS_ATTENTION = "supports_attention"

    #: Model exposes a ``forward_from_emb(emb, ...)`` entry point that accepts
    #: pre-computed embeddings rather than raw input. Required by gradient-based
    #: explainers (IG, DeepSHAP) and learned explainers that perturb the
    #: embedding layer (LXR, LXSR).
    SUPPORTS_EMBEDDING_INPUT = "supports_embedding_input"

    #: Model can return intermediate hidden states.
    SUPPORTS_HIDDEN_STATES = "supports_hidden_states"

    #: Model uses a dedicated mask token in its vocabulary (BERT4Rec).
    HAS_MASK_TOKEN = "has_mask_token"

    #: Model uses positional encodings (SASRec, BERT4Rec). GRU4Rec is sequential
    #: but has no positional embeddings (recurrence is the positional signal).
    HAS_POSITIONAL_ENCODING = "has_positional_encoding"

    #: Forward applies a causal (lower-triangular) attention mask, so position
    #: ``t`` can only attend to positions ``<= t`` (SASRec). BERT4Rec is
    #: bidirectional and does not have this.
    CAUSAL_ATTENTION = "causal_attention"


__all__ = ["Capability", "Family"]