"""The unconstrained fit reverses a known-monotone relationship somewhere."""

from __future__ import annotations

from sklearn.model_selection import train_test_split

from src.config import Settings
from src.data.generate import Dataset, feature_grid
from src.diagnostics.monotonicity import violation_report
from src.models.unconstrained import make_unconstrained


def test_unconstrained_reverses_the_primary_feature(settings: Settings, data: Dataset) -> None:
    feature = settings.primary_feature
    direction = settings.spec(feature).direction

    x = data.x[settings.feature_names]
    y = data.y_reg
    x_train, x_test, y_train, _ = train_test_split(
        x, y, test_size=settings.test_size, random_state=settings.seed
    )
    model = make_unconstrained("xgboost", "regression", settings)
    model.fit(x_train, y_train)

    grid = feature_grid(settings, feature, n_points=120)
    report = violation_report(model, x_test.sample(300, random_state=1), feature, direction, grid)

    assert report.pdp_reversed > 0.02, (
        "the averaged response should reverse over part of the range"
    )
    assert report.ice_any > 0.5, "most individual curves should reverse somewhere"
    assert not report.monotone
