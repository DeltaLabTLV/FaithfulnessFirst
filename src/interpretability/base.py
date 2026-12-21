from __future__ import annotations

from abc import ABC, abstractmethod
from typing import ClassVar

import torch

from src.capabilities import Capability, Family
from src.exceptions import IncompatibleExplainer
from src.interpretability.cudnn_utils import recommender_has_rnn
from src.interpretability.inputs import Attributions, ExplainInput
from src.recommenders.base import BaseRecommender


class BaseExplainer(ABC):
    """ABC for every explanation method.

    Subclasses declare their structural requirements via the class-level
    attributes below; the framework fails fast at construction (``__init__``)
    with :class:`IncompatibleExplainer` if the recommender does not satisfy
    them. This keeps the family / capability check in exactly one place and
    lets the evaluator iterate over a heterogeneous list of explainers
    without re-checking compatibility per batch.

    Attributes:
        name: Registry key; matches ``ExplainerCfg.name``.
        supported_families: Recommender families this explainer can run
            against. A subset of ``{Family.SEQUENTIAL, Family.HISTORY_VECTOR}``.
        required_capabilities: :class:`Capability` flags the recommender
            must declare. Empty for purely forward-pass / random
            explainers; populated for gradient-based (IG, DeepSHAP),
            embedding-based (SpinRec, LXR), or attention-based methods.
        is_dynamic: ``True`` ⇒ the explanation depends on ``ke`` (e.g. an
            oracle that searches the best ``ke``-subset by re-scoring against
            the recommender), so ``explain()`` is called once per
            ``(user, item_rank, ke)``. ``False`` ⇒ the ranking is
            ``ke``-independent and computed once per ``(user, item_rank)``,
            reused across the ``ke`` grid. ``kr`` is metric-side only and is
            not passed to ``explain()``.
        requires_training: ``True`` ⇒ ``fit()`` is non-trivial and the
            explainer is parameterised (learned: LXR, LXSR). Driven by
            :class:`ExplainerTrainer`, not by the evaluator.
    """

    name: ClassVar[str]
    supported_families: ClassVar[frozenset[Family]]
    required_capabilities: ClassVar[frozenset[Capability]] = frozenset()
    is_dynamic: ClassVar[bool] = False
    requires_training: ClassVar[bool] = False

    def __init__(
        self,
        recommender: BaseRecommender,
        *,
        device: torch.device | str = "cpu",
    ) -> None:
        """Bind a frozen recommender to the explainer and validate compatibility.

        Args:
            recommender: A constructed :class:`BaseRecommender` (already
                loaded with weights). DDP-wrapped recommenders are unwrapped
                via ``recommender.module`` so explainers always see the bare
                ``nn.Module``.
            device: Target device for any tensors the explainer allocates
                on its own (the recommender's own device is unchanged).

        Raises:
            IncompatibleExplainer: ``recommender.family`` is not in
                ``cls.supported_families``, or one of
                ``cls.required_capabilities`` is missing from
                ``recommender.capabilities``.
        """
        unwrapped = recommender.module if hasattr(recommender, "module") else recommender
        self._check_compatibility(unwrapped)
        self.recommender: BaseRecommender = unwrapped
        self.device = torch.device(device)
        self._recommender_has_rnn = recommender_has_rnn(self.recommender)

    @classmethod
    def _check_compatibility(cls, recommender: BaseRecommender) -> None:
        if recommender.family not in cls.supported_families:
            raise IncompatibleExplainer(
                explainer_type=cls.__name__,
                recommender_type=type(recommender).__name__,
                family_mismatch=(recommender.family, cls.supported_families),
            )
        missing = cls.required_capabilities - recommender.capabilities
        if missing:
            raise IncompatibleExplainer(
                explainer_type=cls.__name__,
                recommender_type=type(recommender).__name__,
                missing_capabilities=missing,
            )

    @abstractmethod
    def explain(self, inp: ExplainInput, *, ke: int | None = None) -> Attributions:
        """Produce per-position importance scores for one batch.

        Args:
            inp: The batch's :class:`ExplainInput` (family-tagged).
            ke: Only consulted by dynamic explainers (``is_dynamic=True``).
                Stateless / static explainers should ignore it.

        Returns:
            An :class:`Attributions` whose ``importance`` tensor has the
            family's expected shape (SEQUENTIAL: ``[B, L]``;
            HISTORY_VECTOR: ``[B, num_items+1]``).
        """

__all__ = ["BaseExplainer"]
