"""Diagnostics that make the invisible visible: shape, monotonicity and density."""

from src.diagnostics.monotonicity import (
    ViolationReport,
    is_monotone,
    reversed_fraction,
    violation_report,
)
from src.diagnostics.pdp_ice import PdpIce, pdp_ice_curves
from src.diagnostics.regions import (
    REGION_ORDER,
    curve_error_by_region,
    point_error_by_region,
    point_region_labels,
    region_masks,
)

__all__ = [
    "REGION_ORDER",
    "PdpIce",
    "ViolationReport",
    "curve_error_by_region",
    "is_monotone",
    "pdp_ice_curves",
    "point_error_by_region",
    "point_region_labels",
    "region_masks",
    "reversed_fraction",
    "violation_report",
]
