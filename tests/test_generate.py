"""The planted response is monotone in the chosen features BY CONSTRUCTION."""

from __future__ import annotations

import numpy as np

from src.config import Settings
from src.data.generate import Dataset, feature_grid, true_partial
from src.diagnostics.monotonicity import reversed_fraction


def test_planted_truth_is_monotone(settings: Settings) -> None:
    for feature, sign in settings.monotone_directions().items():
        grid = feature_grid(settings, feature, n_points=200)
        curve = true_partial(settings, feature, grid)
        assert reversed_fraction(curve, sign) == 0.0, f"{feature} truth is not monotone"


def test_dataset_shapes_and_targets(settings: Settings, data: Dataset) -> None:
    assert list(data.x.columns) == settings.feature_names
    assert len(data.x) == settings.n_samples
    assert data.y_reg.shape == (settings.n_samples,)
    assert data.y_true.shape == (settings.n_samples,)
    assert set(np.unique(data.y_clf)).issubset({0, 1})


def test_sparse_band_is_thinner_than_a_dense_band(settings: Settings, data: Dataset) -> None:
    feature = settings.primary_feature
    spec = settings.spec(feature)
    assert spec.sparse_region is not None
    low, high = spec.sparse_region
    width = high - low
    values = data.x[feature].to_numpy()

    in_sparse = np.mean((values >= low) & (values <= high))
    in_dense = np.mean((values >= low - width) & (values < low))
    assert in_sparse < in_dense, "the sparse band is not actually thinner"
