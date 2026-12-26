"""Shared fixtures: one planted dataset and a slightly smaller model, reused across tests."""

from __future__ import annotations

import pytest

from src.config import Settings
from src.data.generate import Dataset, make_dataset


@pytest.fixture(scope="session")
def settings() -> Settings:
    """The real config, with a smaller forest so the suite stays fast."""
    cfg = Settings.load()
    cfg.n_estimators = 250
    return cfg


@pytest.fixture(scope="session")
def data(settings: Settings) -> Dataset:
    """The planted-monotone dataset for the session."""
    return make_dataset(settings)
