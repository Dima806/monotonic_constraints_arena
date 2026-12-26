"""The arena: constrained versus unconstrained across the three libraries.

Running this module (``make arena``) fits every library both ways against the one
planted-monotone dataset, prints the comparison, adds the counter-case where a wrong
constraint costs accuracy, and saves the summary table and figure to ``outputs/``.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from src.config import Settings
from src.data.generate import Dataset, make_dataset
from src.evaluation.tradeoff import TradeoffResult, run_tradeoff
from src.models.constrained import make_constrained
from src.models.unconstrained import make_unconstrained
from src.visualisation import plot_library_compare, save_fig, save_json


def run_arena(
    settings: Settings,
    task: str = "regression",
    data: Dataset | None = None,
) -> list[TradeoffResult]:
    """Run the tradeoff for every configured library on one dataset."""
    data = data if data is not None else make_dataset(settings)
    return [run_tradeoff(settings, library, task, data=data) for library in settings.libraries]


def arena_table(results: list[TradeoffResult]) -> pd.DataFrame:
    """Flatten the per-library results into one readable table."""
    rows = []
    for result in results:
        rows.append(
            {
                "library": result.library,
                "rmse_unc": round(result.rmse_unc, 4),
                "rmse_con": round(result.rmse_con, 4),
                "acc_cost_%": round(result.acc_cost_pct, 2),
                "pdp_reversed_unc": round(result.violation_unc.pdp_reversed, 3),
                "ice_any_unc": round(result.violation_unc.ice_any, 3),
                "ice_max_con": round(result.violation_con.ice_max, 6),
                "sparse_gain": round(result.curve_gain.get("sparse", 0.0), 4),
                "extrap_gain": round(result.curve_gain.get("extrapolation", 0.0), 4),
            }
        )
    return pd.DataFrame(rows)


def run_counter_case(
    settings: Settings,
    data: Dataset | None = None,
    library: str = "xgboost",
    feature: str = "utilization",
    wrong_sign: int = 1,
) -> dict[str, float | str]:
    """Constrain a genuinely non-monotone feature and measure the accuracy it costs."""
    data = data if data is not None else make_dataset(settings)
    x = data.x[settings.feature_names]
    y = data.y_reg
    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=settings.test_size, random_state=settings.seed
    )

    unc = make_unconstrained(library, "regression", settings)
    wrong = make_constrained(library, "regression", settings, directions={feature: wrong_sign})
    unc.fit(x_train, y_train)
    wrong.fit(x_train, y_train)

    rmse_unc = float(np.sqrt(np.mean((np.asarray(unc.predict(x_test)) - y_test) ** 2)))
    rmse_wrong = float(np.sqrt(np.mean((np.asarray(wrong.predict(x_test)) - y_test) ** 2)))
    return {
        "library": library,
        "feature": feature,
        "wrong_sign": wrong_sign,
        "rmse_unconstrained": round(rmse_unc, 4),
        "rmse_wrong_constraint": round(rmse_wrong, 4),
        "cost_pct": round(100.0 * (rmse_wrong - rmse_unc) / rmse_unc, 2),
    }


def main() -> None:
    """Fit the arena, print the comparison, and persist the summary."""
    settings = Settings.load()
    data = make_dataset(settings)
    results = run_arena(settings, data=data)
    table = arena_table(results)
    counter = run_counter_case(settings, data=data)

    print("Monotonic Constraints Arena (regression, planted-monotone truth)\n")
    print(table.to_string(index=False))
    print(
        "\nCounter-case: constraining the non-monotone feature "
        f"'{counter['feature']}' costs {counter['cost_pct']}% RMSE "
        f"({counter['rmse_unconstrained']} -> {counter['rmse_wrong_constraint']})."
    )

    save_json(
        {"arena": table.to_dict(orient="records"), "counter_case": counter},
        "arena_regression",
    )
    save_fig(plot_library_compare(table), "arena_library_compare")


if __name__ == "__main__":
    main()
