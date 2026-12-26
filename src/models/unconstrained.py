"""Gradient-boosted models, with or without monotone constraints.

One central factory builds the same model across XGBoost, LightGBM and CatBoost, so
the constrained and unconstrained fits differ by exactly one argument. The sign vector
is aligned to ``settings.feature_names``; fit the model on ``x[settings.feature_names]``.
"""

from __future__ import annotations

from typing import Any

from src.config import Settings

# Third-party estimators are untyped; treat them opaquely.
Estimator = Any

TASKS = ("regression", "classification")


def _constraint_vector(monotone: dict[str, int] | None, feature_names: list[str]) -> list[int]:
    """A per-column sign vector (+1/-1/0) aligned to the feature order."""
    monotone = monotone or {}
    return [int(monotone.get(name, 0)) for name in feature_names]


def make_model(
    library: str,
    task: str,
    settings: Settings,
    monotone: dict[str, int] | None = None,
    **overrides: Any,
) -> Estimator:
    """Build a gradient-boosted estimator.

    ``monotone`` maps feature -> sign (+1 non-decreasing, -1 non-increasing); features
    left out are unconstrained. ``overrides`` are merged into the library-specific
    parameter dict (library-native keys), handy for shrinking the model in tests.
    """
    if task not in TASKS:
        raise ValueError(f"task must be one of {TASKS}, got {task!r}")

    names = settings.feature_names
    vector = _constraint_vector(monotone, names)
    constrained = any(vector)
    seed = settings.seed
    n_trees = settings.n_estimators
    depth = settings.max_depth
    rate = settings.learning_rate
    params: dict[str, Any]

    if library == "xgboost":
        from xgboost import XGBClassifier, XGBRegressor

        params = dict(
            n_estimators=n_trees,
            max_depth=depth,
            learning_rate=rate,
            subsample=0.9,
            colsample_bytree=0.9,
            reg_lambda=1.0,
            random_state=seed,
            n_jobs=2,
            verbosity=0,
            tree_method="hist",
        )
        if constrained:
            params["monotone_constraints"] = tuple(vector)
        params.update(overrides)
        estimator = XGBRegressor if task == "regression" else XGBClassifier
        return estimator(**params)

    if library == "lightgbm":
        from lightgbm import LGBMClassifier, LGBMRegressor

        params = dict(
            n_estimators=n_trees,
            max_depth=depth,
            num_leaves=31,
            learning_rate=rate,
            subsample=0.9,
            subsample_freq=1,
            colsample_bytree=0.9,
            reg_lambda=1.0,
            random_state=seed,
            n_jobs=2,
            verbose=-1,
        )
        if constrained:
            params["monotone_constraints"] = vector
            params["monotone_constraints_method"] = "advanced"
        params.update(overrides)
        estimator = LGBMRegressor if task == "regression" else LGBMClassifier
        return estimator(**params)

    if library == "catboost":
        from catboost import CatBoostClassifier, CatBoostRegressor

        params = dict(
            iterations=n_trees,
            depth=depth,
            learning_rate=rate,
            l2_leaf_reg=3.0,
            random_seed=seed,
            thread_count=2,
            verbose=False,
            allow_writing_files=False,
        )
        if constrained:
            params["monotone_constraints"] = vector
        params.update(overrides)
        estimator = CatBoostRegressor if task == "regression" else CatBoostClassifier
        return estimator(**params)

    raise ValueError(f"unknown library {library!r}; expected xgboost, lightgbm or catboost")


def make_unconstrained(library: str, task: str, settings: Settings, **overrides: Any) -> Estimator:
    """The ordinary, freely fit model (no monotone constraints)."""
    return make_model(library, task, settings, monotone=None, **overrides)
