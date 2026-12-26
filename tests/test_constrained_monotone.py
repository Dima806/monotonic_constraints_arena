"""The constrained fit is monotone on a DENSE GRID, verified for all three libraries.

This is the monotonicity-checked rule: the claim is measured on the fitted response, not
read off the config flag. If monotonicity cannot be verified here, the claim fails.
"""

from __future__ import annotations

import pytest
from sklearn.model_selection import train_test_split

from src.config import Settings
from src.data.generate import Dataset, feature_grid
from src.diagnostics.monotonicity import violation_report
from src.models.constrained import make_constrained


@pytest.mark.parametrize("library", ["xgboost", "lightgbm", "catboost"])
def test_constrained_fit_is_monotone_on_dense_grid(
    settings: Settings, data: Dataset, library: str
) -> None:
    feature = settings.primary_feature
    direction = settings.spec(feature).direction

    x = data.x[settings.feature_names]
    y = data.y_reg
    x_train, x_test, y_train, _ = train_test_split(
        x, y, test_size=settings.test_size, random_state=settings.seed
    )
    model = make_constrained(library, "regression", settings)
    model.fit(x_train, y_train)

    grid = feature_grid(settings, feature, n_points=120)
    report = violation_report(model, x_test.sample(300, random_state=1), feature, direction, grid)

    assert report.ice_max == 0.0, (
        f"{library} constrained fit reverses on the dense grid: ice_max={report.ice_max}"
    )
    assert report.monotone
