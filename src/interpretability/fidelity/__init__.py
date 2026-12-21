"""Fidelity-evaluation subpackage.

Contracts:

* :class:`FidelityMetric` is the streaming ABC for evaluation; subclasses
  declare ``requires_modes`` + ``depends_on_kr`` so the evaluator wires
  exactly which perturbed-score caches each metric needs.
* :class:`Perturbation` is the strategy ABC for input perturbation. Its
  hard (``apply``) and soft (``apply_soft``) variants share one class so
  the eval path and the learned-explainer loss path can never disagree
  on the perturbation taxonomy.
* :class:`FidelityEvaluator` runs the single-pass loop: each
  ``(batch, ke, mode)`` invokes the recommender exactly once and feeds
  the cached scores to every active metric.

Adding a new metric is one new file under ``metrics/``. Adding a new
perturbation is one new class in ``perturbations.py``. The evaluator
itself never changes.
"""

from __future__ import annotations

from src.interpretability.fidelity.cache import AttributionCache, ScoreCache
from src.interpretability.fidelity.dumps import (
    merge_persistent_buffers,
    write_attributions_npz,
    write_results_csv,
)
from src.interpretability.fidelity.evaluator import (
    DumpSpec,
    FidelityEvalResult,
    FidelityEvaluator,
    MetricSpec,
)
from src.interpretability.fidelity.metric import (
    FidelityMetric,
    PerturbationMode,
    UnknownFidelityMetric,
    build_fidelity_metric,
    list_fidelity_metrics,
    register_fidelity_metric,
)
from src.interpretability.fidelity.monotonic import (
    PerUserRecord,
    SliceGroup,
    monotonic_aggregate,
)
from src.interpretability.fidelity.perturbations import (
    Perturbation,
    RetainPerturbation,
    SwapPerturbation,
    SwapRandomPerturbation,
    TruncateLeastPerturbation,
    TruncatePerturbation,
    build_perturbation,
)

# Side-effect imports populate the metric registry.
from src.interpretability.fidelity import metrics  # noqa: F401

__all__ = [
    "AttributionCache",
    "DumpSpec",
    "FidelityEvalResult",
    "FidelityEvaluator",
    "FidelityMetric",
    "MetricSpec",
    "PerUserRecord",
    "Perturbation",
    "PerturbationMode",
    "RetainPerturbation",
    "ScoreCache",
    "SliceGroup",
    "SwapPerturbation",
    "SwapRandomPerturbation",
    "TruncateLeastPerturbation",
    "TruncatePerturbation",
    "UnknownFidelityMetric",
    "build_fidelity_metric",
    "build_perturbation",
    "list_fidelity_metrics",
    "merge_persistent_buffers",
    "monotonic_aggregate",
    "register_fidelity_metric",
    "write_attributions_npz",
    "write_results_csv",
]
