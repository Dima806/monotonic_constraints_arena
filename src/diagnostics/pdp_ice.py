"""Partial-dependence and individual-conditional-expectation curves.

These are the visual half of the project: vary one feature across a dense grid while
holding every other feature at its real value for a sample of rows, and read off the
shape the model actually learned. The PDP is the average; the ICE curves are per row.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.models.unconstrained import Estimator


@dataclass
class PdpIce:
    """Curves for one feature: the grid, the averaged PDP, and the ICE matrix."""

    feature: str
    grid: np.ndarray
    pdp: np.ndarray
    ice: np.ndarray  # shape (n_rows, n_grid)


def _predict(model: Estimator, x: pd.DataFrame) -> np.ndarray:
    """Predict a scalar per row: probability of class 1 if a classifier, else the value."""
    proba = getattr(model, "predict_proba", None)
    if callable(proba):
        return np.asarray(proba(x))[:, 1]
    return np.asarray(model.predict(x))


def pdp_ice_curves(
    model: Estimator,
    x_ref: pd.DataFrame,
    feature: str,
    grid: np.ndarray,
    max_rows: int = 200,
    seed: int = 0,
) -> PdpIce:
    """Compute PDP and ICE curves for ``feature`` over ``grid``.

    ``x_ref`` is subsampled to ``max_rows`` for speed; each grid value is swapped into
    every retained row in turn.
    """
    if len(x_ref) > max_rows:
        x_ref = x_ref.sample(max_rows, random_state=seed)
    grid = np.asarray(grid, dtype=float)

    ice = np.empty((len(x_ref), grid.size), dtype=float)
    scratch = x_ref.copy()
    for column, value in enumerate(grid):
        scratch[feature] = value
        ice[:, column] = _predict(model, scratch)

    return PdpIce(feature=feature, grid=grid, pdp=ice.mean(axis=0), ice=ice)
