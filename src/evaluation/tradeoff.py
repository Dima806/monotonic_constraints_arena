"""The measured case for one library: what the constraint costs and where it helps.

Fit the same model freely and constrained on identical splits, then report three things
against the planted truth: held-out accuracy (the cost), the response-curve error by
region (the gain, which grows as the data thins), and how much each fit reverses.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from src.config import Settings
from src.data.generate import Dataset, feature_grid, make_dataset, true_partial
from src.diagnostics.monotonicity import ViolationReport, violation_report
from src.diagnostics.pdp_ice import pdp_ice_curves
from src.diagnostics.regions import (
    curve_error_by_region,
    point_error_by_region,
    point_region_labels,
)
from src.models.constrained import make_constrained
from src.models.unconstrained import Estimator, make_unconstrained


def _rmse(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.sqrt(np.mean((np.asarray(a) - np.asarray(b)) ** 2)))


@dataclass
class TradeoffResult:
    """Everything one library's arena row needs, plus arrays for the figures."""

    library: str
    task: str
    feature: str
    direction: int
    rmse_unc: float
    rmse_con: float
    acc_cost: float
    acc_cost_pct: float
    curve_err_unc: dict[str, float]
    curve_err_con: dict[str, float]
    curve_gain: dict[str, float]
    point_err_unc: dict[str, float]
    point_err_con: dict[str, float]
    violation_unc: ViolationReport
    violation_con: ViolationReport
    grid: np.ndarray = field(repr=False)
    truth: np.ndarray = field(repr=False)
    pdp_unc: np.ndarray = field(repr=False)
    pdp_con: np.ndarray = field(repr=False)

    @property
    def sparse_gain(self) -> float:
        """Curve-error reduction in the sparse region (positive means the constraint helps)."""
        return self.curve_gain.get("sparse", 0.0)


def run_tradeoff(
    settings: Settings,
    library: str,
    task: str = "regression",
    feature: str | None = None,
    directions: dict[str, int] | None = None,
    data: Dataset | None = None,
    n_ref: int = 400,
) -> TradeoffResult:
    """Fit unconstrained and constrained models and measure the tradeoff."""
    data = data if data is not None else make_dataset(settings)
    feature = feature or settings.primary_feature
    direction = settings.spec(feature).direction

    x = data.x[settings.feature_names]
    y = data.target(task)
    x_train, x_test, y_train, _, _, truth_test = train_test_split(
        x, y, data.y_true, test_size=settings.test_size, random_state=settings.seed
    )

    unc = make_unconstrained(library, task, settings)
    con = make_constrained(library, task, settings, directions=directions)
    unc.fit(x_train, y_train)
    con.fit(x_train, y_train)

    pred_unc = _score(unc, x_test, task)
    pred_con = _score(con, x_test, task)
    rmse_unc = _rmse(pred_unc, y_test_values(x_test, data, task))
    rmse_con = _rmse(pred_con, y_test_values(x_test, data, task))
    acc_cost = rmse_con - rmse_unc
    acc_cost_pct = 100.0 * acc_cost / rmse_unc if rmse_unc else 0.0

    ref = x_test.sample(min(n_ref, len(x_test)), random_state=settings.seed)
    grid_range = feature_grid(settings, feature, n_points=120, pad=0.0)
    grid_ext = feature_grid(settings, feature, n_points=200, pad=0.25)
    truth_ext = true_partial(settings, feature, grid_ext)

    pdp_unc = pdp_ice_curves(unc, ref, feature, grid_ext).pdp
    pdp_con = pdp_ice_curves(con, ref, feature, grid_ext).pdp
    spec = settings.spec(feature)
    curve_err_unc = curve_error_by_region(pdp_unc, truth_ext, grid_ext, spec)
    curve_err_con = curve_error_by_region(pdp_con, truth_ext, grid_ext, spec)
    curve_gain = {
        region: curve_err_unc[region] - curve_err_con[region] for region in curve_err_unc
    }

    labels = point_region_labels(x_test[feature].to_numpy(), spec)
    point_err_unc = point_error_by_region(truth_test, pred_unc, labels, task)
    point_err_con = point_error_by_region(truth_test, pred_con, labels, task)

    violation_unc = violation_report(unc, ref, feature, direction, grid_range)
    violation_con = violation_report(con, ref, feature, direction, grid_range)

    return TradeoffResult(
        library=library,
        task=task,
        feature=feature,
        direction=direction,
        rmse_unc=rmse_unc,
        rmse_con=rmse_con,
        acc_cost=acc_cost,
        acc_cost_pct=acc_cost_pct,
        curve_err_unc=curve_err_unc,
        curve_err_con=curve_err_con,
        curve_gain=curve_gain,
        point_err_unc=point_err_unc,
        point_err_con=point_err_con,
        violation_unc=violation_unc,
        violation_con=violation_con,
        grid=grid_ext,
        truth=truth_ext,
        pdp_unc=pdp_unc,
        pdp_con=pdp_con,
    )


def _score(model: Estimator, x: pd.DataFrame, task: str) -> np.ndarray:
    """Model output used for error: probability for classification, value otherwise."""
    if task == "classification":
        return np.asarray(model.predict_proba(x))[:, 1]
    return np.asarray(model.predict(x))


def y_test_values(x_test: pd.DataFrame, data: Dataset, task: str) -> np.ndarray:
    """The observed target aligned to the held-out rows."""
    return data.target(task)[x_test.index.to_numpy()]
