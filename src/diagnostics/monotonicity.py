"""The dense-grid monotonicity check: is the FITTED response actually monotone?

The project never trusts the constraint flag. It measures the shape the model learned
on a dense grid and reports what fraction of the range moves the wrong way. For the
constrained model every individual (ICE) curve must be monotone, not just the average.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.diagnostics.pdp_ice import pdp_ice_curves
from src.models.unconstrained import Estimator

TOL = 1e-9


def reversed_fraction(curve: np.ndarray, direction: int, tol: float = TOL) -> float:
    """Fraction of adjacent steps that move against ``direction`` (+1 up, -1 down)."""
    curve = np.asarray(curve, dtype=float)
    if curve.size < 2 or direction == 0:
        return 0.0
    steps = np.diff(curve)
    wrong = (direction * steps) < -tol
    return float(np.mean(wrong))


def is_monotone(curve: np.ndarray, direction: int, tol: float = TOL) -> bool:
    """True if ``curve`` never reverses ``direction`` beyond ``tol``."""
    return reversed_fraction(curve, direction, tol) == 0.0


@dataclass
class ViolationReport:
    """How monotone a fitted response is, measured on a dense grid."""

    feature: str
    direction: int
    pdp_reversed: float  # fraction of the averaged curve that reverses
    ice_reversed_mean: float  # mean reversed fraction across ICE curves
    ice_any: float  # fraction of ICE curves with any reversal
    ice_max: float  # worst single ICE reversed fraction (0.0 == every curve monotone)

    @property
    def monotone(self) -> bool:
        """True only if no individual curve reverses anywhere."""
        return self.ice_max == 0.0


def violation_report(
    model: Estimator,
    x_ref: pd.DataFrame,
    feature: str,
    direction: int,
    grid: np.ndarray,
    max_rows: int = 200,
) -> ViolationReport:
    """Measure monotonicity of ``model`` in ``feature`` over ``grid``."""
    curves = pdp_ice_curves(model, x_ref, feature, grid, max_rows=max_rows)
    ice_rev = np.array(
        [reversed_fraction(curves.ice[row], direction) for row in range(curves.ice.shape[0])]
    )
    return ViolationReport(
        feature=feature,
        direction=direction,
        pdp_reversed=reversed_fraction(curves.pdp, direction),
        ice_reversed_mean=float(ice_rev.mean()),
        ice_any=float(np.mean(ice_rev > 0.0)),
        ice_max=float(ice_rev.max()),
    )
