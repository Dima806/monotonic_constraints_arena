"""Vulture whitelist: names that look unused to a static scan but are not dead.

These are the project's public API consumed by the notebooks and the tests (which
vulture does not scan), plus framework hooks. Every entry is hand-checked: if a name is
removed from the code, its line here starts erroring, which is the review signal. Run
``make deadcode`` to see anything NOT covered here.
"""

from __future__ import annotations

from src import config as _config
from src import visualisation as _viz
from src.diagnostics import monotonicity as _mono
from src.diagnostics import regions as _regions
from src.evaluation import tradeoff as _tradeoff
from src.models import interactions as _interactions

# Plotting API used only by the notebooks.
_viz.plot_truth_and_data
_viz.plot_parity
_viz.plot_pdp_ice
_viz.plot_reversed_fraction
_viz.plot_region_gain
_viz.plot_counter_case
_viz.plot_extrapolation
_viz.plot_adverse_action
_viz.plot_arena_summary

# Optional / notebook- and test-facing library API.
_interactions.make_interaction_constrained
_mono.is_monotone
_mono.ViolationReport.ice_reversed_mean
_tradeoff.TradeoffResult.sparse_gain
_regions.point_error_by_region

# Framework hooks.
_config.Settings.model_config
