"""Typed configuration for the arena, loaded from ``config/settings.yaml``.

Every tunable (features, directions, noise, sparsity, seeds, model hyperparameters)
lives in the YAML and is validated here. Nothing downstream hard-codes a knob.
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal, Self

import yaml
from pydantic import BaseModel, Field
from pydantic_settings import BaseSettings, SettingsConfigDict

FeatureKind = Literal["monotone", "non_monotone", "irrelevant"]

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_SETTINGS_PATH = PROJECT_ROOT / "config" / "settings.yaml"


class FeatureSpec(BaseModel):
    """How one feature is sampled and how it drives the planted target."""

    kind: FeatureKind
    direction: int = 0
    beta: float = 0.0
    low: float = 0.0
    high: float = 10.0
    sparse_region: tuple[float, float] | None = None
    sparse_keep: float = 1.0


class Settings(BaseSettings):
    """The whole planted-monotone world, plus the arena's model hyperparameters."""

    model_config = SettingsConfigDict(env_prefix="MCA_", extra="ignore")

    seed: int = 7
    n_samples: int = 6000
    noise_sd: float = 1.5
    test_size: float = 0.25
    baseline: float = 0.0
    class_scale: float = 1.2
    primary_feature: str = "income"

    n_estimators: int = 400
    max_depth: int = 4
    learning_rate: float = 0.05

    libraries: list[str] = Field(default_factory=lambda: ["xgboost", "lightgbm", "catboost"])
    features: dict[str, FeatureSpec]

    @classmethod
    def load(cls, path: str | Path = DEFAULT_SETTINGS_PATH) -> Self:
        """Read and validate settings from a YAML file."""
        data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
        return cls(**data)

    @property
    def feature_names(self) -> list[str]:
        """Feature column order used everywhere (constraints align to this)."""
        return list(self.features)

    def monotone_directions(self) -> dict[str, int]:
        """Map of feature -> declared sign, for the monotone features only."""
        return {
            name: spec.direction for name, spec in self.features.items() if spec.kind == "monotone"
        }

    def spec(self, feature: str) -> FeatureSpec:
        """The spec for one feature."""
        return self.features[feature]
