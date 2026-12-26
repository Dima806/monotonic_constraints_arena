"""Error broken out by data density.

A reversal hides in sparse regions, so the gain from fixing it hides there too. These
helpers split both the response curve and the data points into dense, sparse and
extrapolation regions, so the "where it helps" story shows up where it actually lives
instead of being averaged away.
"""

from __future__ import annotations

import numpy as np

from src.config import FeatureSpec

DENSE = "dense"
SPARSE = "sparse"
EXTRAPOLATION = "extrapolation"
REGION_ORDER = (DENSE, SPARSE, EXTRAPOLATION)


def _center(curve: np.ndarray) -> np.ndarray:
    return np.asarray(curve, dtype=float) - float(np.mean(curve))


def region_masks(grid: np.ndarray, spec: FeatureSpec) -> dict[str, np.ndarray]:
    """Boolean masks over ``grid`` for the dense, sparse and extrapolation regions."""
    grid = np.asarray(grid, dtype=float)
    in_range = (grid >= spec.low) & (grid <= spec.high)
    sparse = np.zeros_like(grid, dtype=bool)
    if spec.sparse_region is not None:
        low, high = spec.sparse_region
        sparse = (grid >= low) & (grid <= high)
    masks = {
        DENSE: in_range & ~sparse,
        SPARSE: in_range & sparse,
        EXTRAPOLATION: ~in_range,
    }
    return {name: mask for name, mask in masks.items() if mask.any()}


def curve_error_by_region(
    curve: np.ndarray, truth: np.ndarray, grid: np.ndarray, spec: FeatureSpec
) -> dict[str, float]:
    """RMSE between a model response curve and the planted truth, per region.

    Both curves are centered first, because a partial-dependence curve only recovers
    the true shape up to an additive constant.
    """
    model_shape = _center(curve)
    true_shape = _center(truth)
    errors: dict[str, float] = {}
    for name, mask in region_masks(grid, spec).items():
        errors[name] = float(np.sqrt(np.mean((model_shape[mask] - true_shape[mask]) ** 2)))
    return errors


def point_region_labels(values: np.ndarray, spec: FeatureSpec) -> np.ndarray:
    """Label each observation dense / sparse / extrapolation by its feature value."""
    values = np.asarray(values, dtype=float)
    labels = np.full(values.shape, DENSE, dtype=object)
    out_of_range = (values < spec.low) | (values > spec.high)
    labels[out_of_range] = EXTRAPOLATION
    if spec.sparse_region is not None:
        low, high = spec.sparse_region
        labels[(values >= low) & (values <= high)] = SPARSE
    return labels


def point_error_by_region(
    y_true: np.ndarray, y_pred: np.ndarray, labels: np.ndarray, task: str = "regression"
) -> dict[str, float]:
    """RMSE (regression) or misclassification rate (classification) per region."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    errors: dict[str, float] = {}
    for name in REGION_ORDER:
        mask = labels == name
        if not mask.any():
            continue
        if task == "regression":
            errors[name] = float(np.sqrt(np.mean((y_true[mask] - y_pred[mask]) ** 2)))
        else:
            errors[name] = float(np.mean((y_pred[mask] > 0.5) != (y_true[mask] > 0.5)))
    return errors
