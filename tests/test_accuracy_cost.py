"""The held-out accuracy cost of the constraint is small on genuinely monotone data."""

from __future__ import annotations

from src.config import Settings
from src.data.generate import Dataset
from src.evaluation.tradeoff import run_tradeoff


def test_constraint_costs_little_accuracy(settings: Settings, data: Dataset) -> None:
    result = run_tradeoff(settings, "xgboost", data=data)

    # The constraint only forbids reversals the data did not truly support, so on monotone
    # data it should cost at most a sliver of held-out RMSE (and may even help).
    assert result.acc_cost_pct < 3.0, f"accuracy cost too large: {result.acc_cost_pct:.2f}%"
    # And it must actually be monotone, otherwise "cheap" would be meaningless.
    assert result.violation_con.ice_max == 0.0
