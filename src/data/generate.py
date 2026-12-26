"""The planted-monotone generator.

The target is monotone in the chosen features BY CONSTRUCTION. The latent score is
an additive sum of per-feature contributions, so holding the other features fixed the
target moves one way in each monotone feature. Noise is added on top, and chosen bands
of the input are deliberately thinned, which is where a free model later invents a
reversal. Because the true direction is known everywhere, every violation and every
repair can be measured against it.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.config import FeatureSpec, Settings


@dataclass
class Dataset:
    """A generated world: features, targets, and the planted truth behind them."""

    x: pd.DataFrame
    y_reg: np.ndarray
    y_clf: np.ndarray
    y_true: np.ndarray
    directions: dict[str, int]
    settings: Settings

    def target(self, task: str) -> np.ndarray:
        """The observed target for a task: ``regression`` or ``classification``."""
        return self.y_reg if task == "regression" else self.y_clf


def _phi(values: np.ndarray, spec: FeatureSpec) -> np.ndarray:
    """Normalized position in [0, 1] across the feature range (not clipped).

    Leaving it unclipped means the planted direction continues past the training
    range, which is exactly what the extrapolation story needs.
    """
    return (values - spec.low) / (spec.high - spec.low)


def _contribution(values: np.ndarray, spec: FeatureSpec) -> np.ndarray:
    """One feature's additive contribution to the latent score."""
    phi = _phi(values, spec)
    if spec.kind == "monotone":
        return spec.direction * spec.beta * phi
    if spec.kind == "non_monotone":
        return spec.beta * 4.0 * (phi - 0.5) ** 2
    return np.zeros_like(values)


def make_dataset(settings: Settings) -> Dataset:
    """Generate the planted-monotone dataset described by ``settings``."""
    rng = np.random.default_rng(settings.seed)
    specs = settings.features
    n_raw = settings.n_samples * 2

    columns = {name: rng.uniform(spec.low, spec.high, n_raw) for name, spec in specs.items()}

    keep = np.ones(n_raw, dtype=bool)
    for name, spec in specs.items():
        if spec.sparse_region is not None and spec.sparse_keep < 1.0:
            low, high = spec.sparse_region
            in_region = (columns[name] >= low) & (columns[name] <= high)
            roll = rng.uniform(size=n_raw)
            keep &= ~(in_region & (roll > spec.sparse_keep))

    index = np.flatnonzero(keep)[: settings.n_samples]
    x = pd.DataFrame({name: columns[name][index] for name in specs})

    latent = np.full(index.size, settings.baseline, dtype=float)
    for name, spec in specs.items():
        latent = latent + _contribution(x[name].to_numpy(), spec)

    noise = rng.normal(0.0, settings.noise_sd, size=index.size)
    y_reg = latent + noise

    center = float(np.median(latent))
    prob = 1.0 / (1.0 + np.exp(-settings.class_scale * (latent - center)))
    y_clf = (rng.uniform(size=index.size) < prob).astype(int)

    return Dataset(
        x=x,
        y_reg=y_reg,
        y_clf=y_clf,
        y_true=latent,
        directions=settings.monotone_directions(),
        settings=settings,
    )


def feature_grid(
    settings: Settings, feature: str, n_points: int = 100, pad: float = 0.0
) -> np.ndarray:
    """A dense, evenly spaced grid over a feature's range.

    ``pad`` > 0 extends the grid past the training range on both sides, for the
    extrapolation views.
    """
    spec = settings.spec(feature)
    span = spec.high - spec.low
    return np.linspace(spec.low - pad * span, spec.high + pad * span, n_points)


def true_partial(settings: Settings, feature: str, grid: np.ndarray) -> np.ndarray:
    """The planted contribution of one feature over a grid (the truth shape).

    This is the true response up to an additive constant from the other features, so
    compare it to a model curve after aligning the two on their means.
    """
    return _contribution(np.asarray(grid, dtype=float), settings.spec(feature))
