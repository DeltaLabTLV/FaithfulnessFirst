"""Concrete fidelity metrics.

Each module side-effect-registers a builder with the central metric
registry via ``@register_fidelity_metric("<name>")``. Adding a metric is
one new file in this directory.
"""

from __future__ import annotations

from src.interpretability.fidelity.metrics import (
    cdcg_ke,
    del_ke,
    ins_cdcg_ke,
    ins_ke,
    neg_kr_ke,
    pos_kr_ke,
)

__all__ = ["cdcg_ke", "del_ke", "ins_cdcg_ke", "ins_ke", "neg_kr_ke", "pos_kr_ke"]
