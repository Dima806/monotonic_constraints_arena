"""A small Streamlit arena for the monotonic-constraints story.

Four views: a shape viewer (unconstrained vs constrained vs planted truth), a sparsity
dial (watch the free model's wiggle grow while the constrained curve stays monotone), a
cost meter (accuracy is barely touched), and a library comparison (the same one-liner in
XGBoost, LightGBM and CatBoost). Run with ``make run``.
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from src.config import Settings
from src.data.generate import make_dataset
from src.evaluation.comparison import arena_table, run_arena
from src.evaluation.tradeoff import TradeoffResult, run_tradeoff
from src.visualisation import (
    plot_accuracy_cost,
    plot_library_compare,
    plot_shape_compare,
)

APP_TREES = 250  # smaller than the full arena so the app stays responsive


@st.cache_resource
def base_settings() -> Settings:
    """Load the config once, for the feature list and shading bounds."""
    return Settings.load()


def _tuned(sparse_keep: float, noise_sd: float) -> Settings:
    settings = Settings.load()
    settings.n_estimators = APP_TREES
    settings.noise_sd = noise_sd
    settings.features[settings.primary_feature].sparse_keep = sparse_keep
    return settings


@st.cache_data
def tradeoff_for(
    feature: str, sparse_keep: float, noise_sd: float, library: str
) -> TradeoffResult:
    """Cached single-library tradeoff for the shape and sparsity views."""
    settings = _tuned(sparse_keep, noise_sd)
    return run_tradeoff(settings, library, feature=feature)


@st.cache_data
def arena_for(sparse_keep: float, noise_sd: float) -> pd.DataFrame:
    """Cached arena table across all configured libraries."""
    settings = _tuned(sparse_keep, noise_sd)
    data = make_dataset(settings)
    return arena_table(run_arena(settings, data=data))


def _show(fig: plt.Figure) -> None:
    st.pyplot(fig)
    plt.close(fig)


def shape_viewer(settings: Settings) -> None:
    st.subheader("Shape viewer")
    st.write("Pick a feature and compare the fitted response shapes against the planted truth.")
    feature = st.selectbox("feature", settings.feature_names, index=0)
    result = tradeoff_for(feature, 0.08, settings.noise_sd, "xgboost")
    _show(plot_shape_compare(result, settings.spec(feature)))
    left, right = st.columns(2)
    left.metric("unconstrained range reversed", f"{result.violation_unc.pdp_reversed:.1%}")
    right.metric("constrained range reversed", f"{result.violation_con.ice_max:.1%}")


def sparsity_dial(settings: Settings) -> None:
    st.subheader("Sparsity dial")
    st.write("Thin the sparse band and watch the free model invent a bigger reversal.")
    keep = st.slider("fraction of points kept in the sparse band", 0.02, 1.0, 0.08, 0.02)
    feature = settings.primary_feature
    result = tradeoff_for(feature, keep, settings.noise_sd, "xgboost")
    _show(plot_shape_compare(result, settings.spec(feature)))
    st.metric("unconstrained range reversed", f"{result.violation_unc.pdp_reversed:.1%}")


def cost_meter(settings: Settings) -> None:
    st.subheader("Cost meter")
    st.write("Held-out accuracy, unconstrained versus constrained. The cost is tiny.")
    noise = st.slider("noise level", 0.5, 3.0, settings.noise_sd, 0.25)
    table = arena_for(0.08, noise)
    _show(plot_accuracy_cost(table))
    st.dataframe(table, width="stretch")


def library_compare(settings: Settings) -> None:
    st.subheader("Library compare")
    st.write("The same constraint removes the reversal in all three libraries.")
    table = arena_for(0.08, settings.noise_sd)
    _show(plot_library_compare(table))
    st.dataframe(table, width="stretch")


def main() -> None:
    st.set_page_config(page_title="Monotonic Constraints Arena", layout="wide")
    st.title("Monotonic Constraints Arena")
    st.caption(
        "Your model learned that paying more makes you less risky. "
        "One line of constraint, measured against a planted-monotone truth."
    )
    settings = base_settings()
    tabs = st.tabs(["Shape viewer", "Sparsity dial", "Cost meter", "Library compare"])
    with tabs[0]:
        shape_viewer(settings)
    with tabs[1]:
        sparsity_dial(settings)
    with tabs[2]:
        cost_meter(settings)
    with tabs[3]:
        library_compare(settings)


main()
