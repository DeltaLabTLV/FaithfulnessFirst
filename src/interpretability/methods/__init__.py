"""
Each module here side-effect-registers its explainer with the central
registry via ``@register_explainer("<name>")``. New baselines drop in as one new file;
"""

from __future__ import annotations

from src.interpretability.methods import ig  # noqa: F401  (SPINRec restricted to the zero baseline)
from src.interpretability.methods import lime  # noqa: F401
from src.interpretability.methods import lire  # noqa: F401
from src.interpretability.methods import lxr  # noqa: F401  (sub-package: learned explainer + lxr_itf)
from src.interpretability.methods import pls  # noqa: F401
from src.interpretability.methods import pop  # noqa: F401
from src.interpretability.methods import random  # noqa: F401
from src.interpretability.methods import reverse  # noqa: F401
from src.interpretability.methods import shap  # noqa: F401
from src.interpretability.methods import spinrec  # noqa: F401

__all__: list[str] = []
