from __future__ import annotations

from abc import abstractmethod
from typing import Any, ClassVar, Literal

import torch
import torch.nn as nn

from src.capabilities import Capability, Family
from src.exceptions import MissingCapability


class BaseRecommender(nn.Module):
    """ABC for every recommender.

    Owns the training-lifecycle abstracts (calculate_loss, full_sort_predict),
    not architecture abstracts (forward) — the model is the source of truth
    for its own loss and eval scoring; the trainer just calls these methods.

    Family-specific shape handling lives on family bases
    (BaseSequentialRecommender, BaseHistoryVectorRecommender). Capability hooks
    (forward_from_emb, embedding_layer, attention_weights) live on mixins in
    src.recommenders.mixins — a class without the mixin doesn't have the method.

    Capabilities are auto-merged in __init_subclass__: a subclass's final
    capabilities = its own + parents' + mixins'. Concrete models only declare
    the new flags they bring (e.g. CAUSAL_ATTENTION).
    """

    family: ClassVar[Family]
    capabilities: ClassVar[frozenset[Capability]] = frozenset()
    #How model's raw logits (the universal forward() output) map to a probability "sigmoid" for per-item pointwise
    #objectives (MLP, NCF), "softmax" for catalog-competitive objectives (VAE, sequential models).
    score_activation: ClassVar[Literal["sigmoid", "softmax"]]

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        merged: set[Capability] = set(cls.__dict__.get("capabilities", frozenset()))
        for base in cls.__mro__[1:]:
            mixin_caps = getattr(base, "_mixin_capabilities", None)
            if isinstance(mixin_caps, frozenset):
                merged |= mixin_caps
            inherited = base.__dict__.get("capabilities")
            if isinstance(inherited, frozenset):
                merged |= inherited
        cls.capabilities = frozenset(merged)

    def __init__(self, num_items: int, **kwargs: Any) -> None:
        super().__init__()
        self.num_items = num_items
        if not hasattr(type(self), "family"):
            raise TypeError(
                f"{type(self).__name__} must declare a class-level `family: Family`"
            )
        if getattr(type(self), "score_activation", None) not in ("sigmoid", "softmax"):
            raise TypeError(
                f"{type(self).__name__} must declare a class-level "
                "`score_activation: Literal['sigmoid', 'softmax']`"
            )

    @abstractmethod
    def calculate_loss(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        """Return a scalar training loss for one collate-produced batch.

        batch is the dict from the family's collate fn:
        sequential -> {inputs, attention_mask, labels, ...},
        history-vector -> {history, target, ...}.
        """

    @abstractmethod
    def full_sort_predict(
        self, batch: dict[str, torch.Tensor]
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Score the catalog for evaluation. Returns (scores, labels).

        Both tensors share the first dimension so the trainer feeds them
        straight into a metric. Shapes by family / mode:

        - History-vector: scores [B, V], labels [B].
        - Sequential leave-one-out (labels [B]): scores [B, V], labels [B].
        - Sequential gpt/MLM (labels [B, L] with -100 ignores): successive — filter to valid positions, return scores [N, V], labels [N].
        """

    def require_capability(self, cap: Capability) -> None:
        if cap not in self.capabilities:
            raise MissingCapability(cap, type(self).__name__)

    @property
    def model_type(self) -> str:
        return type(self).__name__.lower()

    def freeze(self) -> None:
        """Disable gradients and switch to eval mode."""
        for param in self.parameters():
            param.requires_grad = False
        self.eval()


__all__ = ["BaseRecommender"]
