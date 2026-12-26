"""The constraint reduces response-curve error vs truth in the sparse and edge regions.

Measured as the shape error of the partial-dependence curve against the planted truth,
which is exactly what the constraint repairs where the data is too thin to.
"""

from __future__ import annotations

from src.config import Settings
from src.data.generate import Dataset
from src.evaluation.tradeoff import run_tradeoff


def test_constraint_helps_in_sparse_and_extrapolation(settings: Settings, data: Dataset) -> None:
    result = run_tradeoff(settings, "xgboost", data=data)

    assert "sparse" in result.curve_gain
    assert "extrapolation" in result.curve_gain
    assert result.curve_gain["sparse"] > 0.0, "constraint should help the sparse region"
    assert result.curve_gain["extrapolation"] > 0.0, "constraint should help extrapolation"
    # The gain should be largest where the data is thinnest.
    assert result.curve_gain["extrapolation"] >= result.curve_gain["dense"]
