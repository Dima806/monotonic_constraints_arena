"""Optional interaction constraints.

A monotone constraint says which way a feature pushes the target; an interaction
constraint says which features are even allowed to combine. XGBoost and LightGBM both
take a list of allowed feature groups. CatBoost has no direct equivalent.
"""

from __future__ import annotations

from typing import Any

from src.config import Settings
from src.models.constrained import make_constrained
from src.models.unconstrained import Estimator


def make_interaction_constrained(
    library: str,
    task: str,
    settings: Settings,
    groups: list[list[str]],
    directions: dict[str, int] | None = None,
    **overrides: Any,
) -> Estimator:
    """A GBM with monotone constraints plus interaction groups.

    ``groups`` is a list of feature-name groups; only features within the same group
    may interact. Returns a model ready to ``fit``.
    """
    names = settings.feature_names
    index = {name: position for position, name in enumerate(names)}
    grouped = [[index[name] for name in group] for group in groups]

    if library == "xgboost" or library == "lightgbm":
        overrides["interaction_constraints"] = grouped
    elif library == "catboost":
        raise NotImplementedError("CatBoost has no interaction-constraint equivalent")
    else:
        raise ValueError(f"unknown library {library!r}")

    return make_constrained(library, task, settings, directions=directions, **overrides)
