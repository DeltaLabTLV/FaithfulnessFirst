from __future__ import annotations

from src.interpretability.base import BaseExplainer
from src.interpretability.inputs import Attributions, ExplainInput
from src.interpretability.registry import (
    UnknownExplainer,
    build_explainer,
    list_explainers,
    register_explainer,
)


#Importing this package side-effect-registers every concrete explainer
#declared in ``methods/`` (single-file baselines plus the learned ``lxr``
#sub-package). Downstream code that calls :func:`build_explainer` can
#therefore rely on the registry being populated after a single
#``import src.interpretability``.
from src.interpretability import methods  # noqa: F401

__all__ = [
    "Attributions",
    "BaseExplainer",
    "ExplainInput",
    "UnknownExplainer",
    "build_explainer",
    "list_explainers",
    "register_explainer",
]
