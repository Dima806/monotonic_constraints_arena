"""The constrained model: the same GBM with monotone constraints switched on.

The fix is one argument. By default the constraints come straight from the planted
directions in the config, so the model is told exactly what the world already knows.
"""

from __future__ import annotations

from typing import Any

from src.config import Settings
from src.models.unconstrained import Estimator, make_model


def make_constrained(
    library: str,
    task: str,
    settings: Settings,
    directions: dict[str, int] | None = None,
    **overrides: Any,
) -> Estimator:
    """A GBM with monotone constraints.

    ``directions`` maps feature -> sign; when omitted it defaults to the known-monotone
    features from the config. Pass a custom map (for example a deliberately wrong sign
    on a non-monotone feature) to study what a mistaken constraint costs.
    """
    directions = directions if directions is not None else settings.monotone_directions()
    return make_model(library, task, settings, monotone=directions, **overrides)
