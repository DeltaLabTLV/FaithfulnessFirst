from __future__ import annotations

from collections.abc import Iterable
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from capabilities import Capability, Family


class XaiRecsysError(Exception):
    """Base class for all domain errors raised by xai_recsys."""


class IncompatibleExplainer(XaiRecsysError):
    """An explainer cannot operate on the given recommender.

    Raised at explainer construction when the recommender lacks one or more
    required capabilities, or when the recommender's family is not in the
    explainer's supported families.
    """

    def __init__(
        self,
        explainer_type: str,
        recommender_type: str,
        *,
        missing_capabilities: Iterable[Capability] | None = None,
        family_mismatch: tuple[Family, Iterable[Family]] | None = None,
    ) -> None:
        self.explainer_type = explainer_type
        self.recommender_type = recommender_type
        self.missing_capabilities = tuple(missing_capabilities or ())
        self.family_mismatch = family_mismatch

        parts = [f"{explainer_type!r} is incompatible with {recommender_type!r}"]
        if self.missing_capabilities:
            names = ", ".join(c.value for c in self.missing_capabilities)
            parts.append(f"missing capabilities: {names}")
        if family_mismatch is not None:
            got, supported = family_mismatch
            allowed = ", ".join(f.value for f in supported)
            parts.append(f"family {got.value!r} not in supported families {{{allowed}}}")
        super().__init__("; ".join(parts))


class MissingCapability(XaiRecsysError):
    """Code path requires a capability the recommender does not declare.

    Distinct from `IncompatibleExplainer`: this is for runtime call sites
    (e.g., a metric tries to read attention weights) where construction
    succeeded but a later operation cannot proceed.
    """

    def __init__(self, capability: Capability, recommender_type: str, context: str = "") -> None:
        self.capability = capability
        self.recommender_type = recommender_type
        self.context = context
        suffix = f" ({context})" if context else ""
        super().__init__(
            f"{recommender_type!r} does not support capability {capability.value!r}{suffix}"
        )


class InvalidPerturbation(XaiRecsysError):
    """A perturbation strategy cannot be applied to the given input.

    Examples: ``Truncate(k_e=10)`` requested on a sequence of length 5;
    ``Swap`` requested on a model with no item embeddings.
    """

    def __init__(self, perturbation_type: str, reason: str) -> None:
        self.perturbation_type = perturbation_type
        self.reason = reason
        super().__init__(f"perturbation {perturbation_type!r} cannot be applied: {reason}")


class ArtifactNotFound(XaiRecsysError):
    """A W&B (or local) artifact could not be resolved.

    Carries the artifact path so callers can offer guidance ("run the sweep
    first", "check WANDB_ENTITY", etc.).
    """

    def __init__(self, artifact_path: str, reason: str = "") -> None:
        self.artifact_path = artifact_path
        self.reason = reason
        msg = f"artifact not found: {artifact_path!r}"
        if reason:
            msg += f" ({reason})"
        super().__init__(msg)


class MetricNotApplicable(XaiRecsysError):
    """A fidelity metric cannot be computed for the given input or recommender.

    Examples: ``CDCG@k_e=20`` on a sequence of length 5; an attention-fidelity
    metric on GRU4Rec.
    """

    def __init__(self, metric_name: str, reason: str) -> None:
        self.metric_name = metric_name
        self.reason = reason
        super().__init__(f"metric {metric_name!r} not applicable: {reason}")


class IncompatibleSplit(XaiRecsysError):
    """A split strategy was requested that doesn't fit the current pipeline.

    Example: ``RandomFractionSplit`` against a sequential pipeline (the
    sequential pipeline needs temporal ordering), or ``GlobalTimeSplit``
    against a dataset without ``timestamp_col``.
    """

    def __init__(self, strategy: str, reason: str) -> None:
        self.strategy = strategy
        self.reason = reason
        super().__init__(f"split strategy {strategy!r} is incompatible: {reason}")


class UnknownDatasetConfig(XaiRecsysError):
    """A dataset YAML could not be located by name.

    Datasets are declared as YAML files under ``configs/dataset/``. This is
    raised when a caller asks for a dataset name that doesn't have a
    corresponding YAML — the message lists the available names so typos are
    cheap to fix.
    """

    def __init__(self, name: str, available: list[str]) -> None:
        self.name = name
        self.available = tuple(available)
        super().__init__(
            f"unknown dataset {name!r}; available: {sorted(self.available)}"
        )


__all__ = [
    "ArtifactNotFound",
    "IncompatibleExplainer",
    "IncompatibleSplit",
    "InvalidPerturbation",
    "MetricNotApplicable",
    "MissingCapability",
    "UnknownDatasetConfig",
    "XaiRecsysError",
]