"""Shared plotting and output persistence.

Every figure reads as one system: the planted truth is always the black dashed line,
the unconstrained fit is orange, the constrained fit is blue, the sparse band is amber
and extrapolation is grey. Plot functions return a Matplotlib figure; saving a PNG and
dumping JSON are separate so notebooks can display a figure and persist it in one step.
"""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path
from typing import TYPE_CHECKING, Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure

    from src.config import FeatureSpec
    from src.data.generate import Dataset
    from src.diagnostics.pdp_ice import PdpIce
    from src.evaluation.tradeoff import TradeoffResult

PROJECT_ROOT = Path(__file__).resolve().parent.parent
FIG_DIR = PROJECT_ROOT / "outputs" / "figures"
DATA_DIR = PROJECT_ROOT / "outputs" / "data"

TRUTH = "#111827"  # planted truth: near-black, dashed
UNC = "#E66101"  # unconstrained: orange
CON = "#2166AC"  # constrained: blue
SPARSE_SHADE = "#F4C95D"  # sparse band: amber
EXTRAP_SHADE = "#BDBDBD"  # extrapolation: grey


def set_style() -> None:
    """Apply one readable, consistent Matplotlib style for every figure."""
    plt.rcParams.update(
        {
            "figure.dpi": 110,
            "savefig.dpi": 140,
            "savefig.bbox": "tight",
            "font.size": 12,
            "axes.titlesize": 14,
            "axes.titleweight": "bold",
            "axes.labelsize": 12,
            "legend.fontsize": 10.5,
            "xtick.labelsize": 11,
            "ytick.labelsize": 11,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "legend.frameon": True,
            "legend.framealpha": 0.9,
        }
    )


set_style()


def save_fig(fig: Figure, name: str) -> Path:
    """Save a figure as a PNG under ``outputs/figures`` and return its path."""
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    path = FIG_DIR / f"{name}.png"
    fig.savefig(path)
    return path


def _json_default(obj: Any) -> Any:
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        return dataclasses.asdict(obj)
    raise TypeError(f"not JSON serializable: {type(obj).__name__}")


def save_json(obj: Any, name: str) -> Path:
    """Save numbers or text as JSON under ``outputs/data`` and return its path."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    path = DATA_DIR / f"{name}.json"
    with path.open("w", encoding="utf-8") as handle:
        json.dump(obj, handle, indent=2, default=_json_default)
    return path


def _centered(curve: np.ndarray) -> np.ndarray:
    curve = np.asarray(curve, dtype=float)
    return curve - float(curve.mean())


def _shade_regions(ax: Axes, spec: FeatureSpec, label: bool = True) -> None:
    """Shade the sparse band (amber) and the extrapolation zones (grey)."""
    x_min, x_max = ax.get_xlim()
    if x_min < spec.low:
        ax.axvspan(x_min, spec.low, color=EXTRAP_SHADE, alpha=0.35, zorder=0)
    if x_max > spec.high:
        ax.axvspan(
            spec.high,
            x_max,
            color=EXTRAP_SHADE,
            alpha=0.35,
            zorder=0,
            label="extrapolation" if label else None,
        )
    if spec.sparse_region is not None:
        low, high = spec.sparse_region
        ax.axvspan(
            low,
            high,
            color=SPARSE_SHADE,
            alpha=0.35,
            zorder=0,
            label="sparse region" if label else None,
        )


def plot_truth_and_data(data: Dataset, feature: str, max_points: int = 1500) -> Figure:
    """Scatter the target against one feature, with the planted truth overlaid."""
    from src.data.generate import true_partial

    rng = np.random.default_rng(0)
    values = data.x[feature].to_numpy()
    target = data.y_reg
    if values.size > max_points:
        pick = rng.choice(values.size, size=max_points, replace=False)
        values, target = values[pick], target[pick]

    order = np.argsort(values)
    grid = np.linspace(values.min(), values.max(), 200)
    shape = true_partial(data.settings, feature, grid)
    offset = float(np.mean(data.y_reg)) - float(np.mean(shape))

    fig, ax = plt.subplots(figsize=(9, 5.5))
    ax.scatter(
        values[order], target[order], s=8, alpha=0.25, color="#6B7280", label="observations"
    )
    ax.plot(grid, shape + offset, color=TRUTH, ls="--", lw=2.4, label="planted truth")
    ax.set_xlabel(feature)
    ax.set_ylabel("target (risk score)")
    ax.set_title(f"The relationship everyone knows: risk vs {feature}")
    ax.legend(loc="best")
    return fig


def plot_parity(y_obs: np.ndarray, y_pred: np.ndarray, title: str) -> Figure:
    """Predicted against observed, with the diagonal and the held-out RMSE."""
    y_obs = np.asarray(y_obs, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    rmse = float(np.sqrt(np.mean((y_obs - y_pred) ** 2)))
    lo = float(min(y_obs.min(), y_pred.min()))
    hi = float(max(y_obs.max(), y_pred.max()))

    fig, ax = plt.subplots(figsize=(6.5, 6.2))
    ax.scatter(y_obs, y_pred, s=9, alpha=0.3, color=UNC)
    ax.plot([lo, hi], [lo, hi], color=TRUTH, ls="--", lw=2.0, label="perfect")
    ax.set_xlabel("observed")
    ax.set_ylabel("predicted")
    ax.set_title(title)
    ax.text(
        0.05,
        0.92,
        f"held-out RMSE = {rmse:.3f}",
        transform=ax.transAxes,
        fontsize=12,
        bbox=dict(boxstyle="round", fc="white", ec="#9CA3AF"),
    )
    ax.legend(loc="lower right")
    return fig


def plot_pdp_ice(
    curves: PdpIce, truth: np.ndarray, spec: FeatureSpec, title: str, n_show: int = 40
) -> Figure:
    """ICE spread plus the PDP for the unconstrained fit, against the planted truth."""
    rng = np.random.default_rng(0)
    grid = curves.grid
    rows = curves.ice.shape[0]
    picks = rng.choice(rows, size=min(n_show, rows), replace=False)

    fig, ax = plt.subplots(figsize=(9.2, 5.6))
    for row in picks:
        ax.plot(grid, _centered(curves.ice[row]), color=UNC, alpha=0.1, lw=0.8)
    ax.plot(grid, _centered(curves.pdp), color=UNC, lw=2.8, label="unconstrained (PDP)")
    ax.plot(grid, _centered(truth), color=TRUTH, ls="--", lw=2.4, label="planted truth")
    _shade_regions(ax, spec)
    ax.set_xlabel(curves.feature)
    ax.set_ylabel("response (centered)")
    ax.set_title(title)
    ax.legend(loc="best")
    return fig


def _shape_axes(ax: Axes, result: TradeoffResult, spec: FeatureSpec) -> None:
    grid = result.grid
    ax.plot(grid, _centered(result.pdp_unc), color=UNC, lw=2.6, label="unconstrained")
    ax.plot(grid, _centered(result.pdp_con), color=CON, lw=2.6, label="constrained")
    ax.plot(grid, _centered(result.truth), color=TRUTH, ls="--", lw=2.4, label="planted truth")
    _shade_regions(ax, spec)
    ax.set_xlabel(result.feature)
    ax.set_ylabel("response (centered)")


def plot_shape_compare(
    result: TradeoffResult, spec: FeatureSpec, title: str | None = None
) -> Figure:
    """Unconstrained versus constrained response, both against the planted truth."""
    fig, ax = plt.subplots(figsize=(9.2, 5.6))
    _shape_axes(ax, result, spec)
    ax.set_title(title or f"The one-line fix on '{result.feature}' ({result.library})")
    ax.legend(loc="best")
    return fig


def plot_extrapolation(
    result: TradeoffResult, spec: FeatureSpec, title: str | None = None
) -> Figure:
    """The same shapes, framed so the extrapolation edges carry the story."""
    fig, ax = plt.subplots(figsize=(9.2, 5.6))
    _shape_axes(ax, result, spec)
    ax.axvline(spec.low, color="#374151", lw=1.0, ls=":")
    ax.axvline(spec.high, color="#374151", lw=1.0, ls=":")
    ax.set_title(title or "Beyond the data: the free model points the wrong way")
    ax.legend(loc="lower left")
    return fig


def plot_adverse_action(
    grid: np.ndarray,
    ice_unc: np.ndarray,
    ice_con: np.ndarray,
    truth: np.ndarray,
    spec: FeatureSpec,
    title: str | None = None,
) -> Figure:
    """One customer's curve: the free model lets risk rise as income rises."""
    fig, ax = plt.subplots(figsize=(9.2, 5.6))
    ax.plot(grid, _centered(ice_unc), color=UNC, lw=2.6, label="unconstrained (this customer)")
    ax.plot(grid, _centered(ice_con), color=CON, lw=2.6, label="constrained (this customer)")
    ax.plot(grid, _centered(truth), color=TRUTH, ls="--", lw=2.2, label="planted truth")
    _shade_regions(ax, spec)
    ax.set_xlabel("income")
    ax.set_ylabel("predicted risk (centered)")
    ax.set_title(title or "Adverse action: 'your higher income raised your risk'")
    ax.legend(loc="best")
    return fig


def _grouped_bars(
    ax: Axes,
    labels: list[str],
    left: np.ndarray,
    right: np.ndarray,
    left_name: str,
    right_name: str,
) -> None:
    x = np.arange(len(labels))
    width = 0.38
    ax.bar(x - width / 2, left, width, color=UNC, label=left_name)
    ax.bar(x + width / 2, right, width, color=CON, label=right_name)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)


def plot_accuracy_cost(table: pd.DataFrame) -> Figure:
    """Held-out accuracy, unconstrained versus constrained, per library."""
    labels = table["library"].tolist()
    fig, ax = plt.subplots(figsize=(8.8, 5.4))
    _grouped_bars(
        ax,
        labels,
        table["rmse_unc"].to_numpy(),
        table["rmse_con"].to_numpy(),
        "unconstrained",
        "constrained",
    )
    for i, pct in enumerate(table["acc_cost_%"].tolist()):
        ax.annotate(
            f"{pct:+.2f}%",
            (i, max(table["rmse_unc"].max(), table["rmse_con"].max())),
            ha="center",
            va="bottom",
            fontsize=10,
        )
    ax.set_ylim(0, float(max(table["rmse_unc"].max(), table["rmse_con"].max())) * 1.18)
    ax.set_ylabel("held-out RMSE")
    ax.set_title("What the constraint costs: almost nothing")
    ax.legend(loc="center left", bbox_to_anchor=(1.01, 0.5))
    return fig


def plot_reversed_fraction(table: pd.DataFrame) -> Figure:
    """How much of the range each unconstrained fit reverses, per library."""
    labels = table["library"].tolist()
    fig, ax = plt.subplots(figsize=(8.8, 5.4))
    _grouped_bars(
        ax,
        labels,
        table["pdp_reversed_unc"].to_numpy(),
        table["ice_any_unc"].to_numpy(),
        "PDP range reversed",
        "ICE curves with a reversal",
    )
    ax.set_ylabel("fraction")
    ax.set_ylim(0, 1.28)
    ax.set_title("The free model reverses a known-monotone relationship")
    ax.legend(loc="upper center", ncol=2)
    return fig


def plot_region_gain(result: TradeoffResult, title: str | None = None) -> Figure:
    """Response-curve error vs truth, unconstrained versus constrained, by region."""
    from src.diagnostics.regions import REGION_ORDER

    regions = [r for r in REGION_ORDER if r in result.curve_err_unc]
    unc = np.array([result.curve_err_unc[r] for r in regions])
    con = np.array([result.curve_err_con[r] for r in regions])
    fig, ax = plt.subplots(figsize=(8.8, 5.4))
    _grouped_bars(ax, regions, unc, con, "unconstrained", "constrained")
    for i, region in enumerate(regions):
        ax.annotate(
            f"gain {result.curve_gain[region]:+.3f}",
            (i, max(unc[i], con[i])),
            ha="center",
            va="bottom",
            fontsize=9.5,
        )
    ax.set_ylim(0, float(max(unc.max(), con.max())) * 1.2)
    ax.set_ylabel("curve RMSE vs planted truth")
    ax.set_title(title or f"Where the constraint helps ({result.library})")
    ax.legend(loc="upper left")
    return fig


def plot_counter_case(counter: dict[str, Any]) -> Figure:
    """A deliberately wrong constraint on a non-monotone feature costs accuracy."""
    fig, ax = plt.subplots(figsize=(7.2, 5.4))
    names = ["unconstrained", f"wrong constraint\non '{counter['feature']}'"]
    values = [counter["rmse_unconstrained"], counter["rmse_wrong_constraint"]]
    ax.bar(names, values, color=[UNC, CON], width=0.6)
    ax.set_ylabel("held-out RMSE")
    ax.set_title(f"A wrong constraint is not free: +{counter['cost_pct']}% RMSE")
    for i, value in enumerate(values):
        ax.annotate(f"{value:.3f}", (i, value), ha="center", va="bottom", fontsize=11)
    return fig


def plot_library_compare(table: pd.DataFrame) -> Figure:
    """Side by side: accuracy stays level while the reversal is removed."""
    labels = table["library"].tolist()
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.4))
    _grouped_bars(
        axes[0],
        labels,
        table["rmse_unc"].to_numpy(),
        table["rmse_con"].to_numpy(),
        "unconstrained",
        "constrained",
    )
    axes[0].set_ylim(0, float(max(table["rmse_unc"].max(), table["rmse_con"].max())) * 1.3)
    axes[0].set_ylabel("held-out RMSE")
    axes[0].set_title("Accuracy: essentially unchanged")
    axes[0].legend(loc="upper center", ncol=2)

    _grouped_bars(
        axes[1],
        labels,
        table["pdp_reversed_unc"].to_numpy(),
        table["ice_max_con"].to_numpy(),
        "unconstrained reversed",
        "constrained reversed",
    )
    axes[1].set_ylabel("fraction of range reversed")
    axes[1].set_ylim(0, max(0.05, float(table["pdp_reversed_unc"].max()) * 1.4))
    axes[1].set_title("Monotonicity: restored (one line, three libraries)")
    axes[1].legend(loc="upper right")
    fig.suptitle(
        "The same constraint in XGBoost, LightGBM and CatBoost", fontsize=15, fontweight="bold"
    )
    return fig


def plot_arena_summary(table: pd.DataFrame) -> Figure:
    """Cost near zero on the left, gain where the data is thin on the right."""
    labels = table["library"].tolist()
    x = np.arange(len(labels))
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.4))

    axes[0].bar(x, table["acc_cost_%"].to_numpy(), color=CON, width=0.55)
    axes[0].axhline(0, color=TRUTH, lw=1.0)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels)
    axes[0].set_ylabel("accuracy cost (%)")
    axes[0].set_title("Cost of the constraint: ~0%")

    _grouped_bars(
        axes[1],
        labels,
        table["sparse_gain"].to_numpy(),
        table["extrap_gain"].to_numpy(),
        "sparse-region gain",
        "extrapolation gain",
    )
    axes[1].set_ylabel("curve-error reduction vs truth")
    axes[1].set_title("Gain grows where data is thin")
    axes[1].legend(loc="best")
    fig.suptitle(
        "Constrain what you know: near-free, and it pays off in the thin regions",
        fontsize=15,
        fontweight="bold",
    )
    return fig
