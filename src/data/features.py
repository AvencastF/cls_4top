"""Feature validation and preprocessing."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

import numpy as np
import pandas as pd

from src.config import PreprocessingConfig


@dataclass(frozen=True)
class FeaturePreprocessor:
    """Simple feature preprocessor fitted on the training split."""

    features: list[str]
    replace_infinite_with_nan: bool
    missing_value_strategy: str
    impute_strategy: str
    impute_values: dict[str, float] = field(default_factory=dict)

    def transform(self, frame: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, int]]:
        """Apply preprocessing to a dataframe."""
        transformed = frame.copy()
        transformed.loc[:, self.features] = transformed.loc[:, self.features].apply(pd.to_numeric, errors="coerce")
        if self.replace_infinite_with_nan:
            transformed.loc[:, self.features] = transformed.loc[:, self.features].replace([np.inf, -np.inf], np.nan)

        rows_before = len(transformed)
        if self.missing_value_strategy == "drop":
            transformed = transformed.dropna(subset=self.features).copy()
        elif self.missing_value_strategy == "impute_median":
            for feature, value in self.impute_values.items():
                transformed[feature] = transformed[feature].fillna(value)
        else:
            raise ValueError(
                f"Unsupported missing_value_strategy '{self.missing_value_strategy}'. "
                "Supported strategies: drop, impute_median."
            )

        summary = {
            "rows_before": rows_before,
            "rows_after": len(transformed),
            "rows_removed": rows_before - len(transformed),
        }
        return transformed, summary

    def to_dict(self) -> dict[str, object]:
        """Return a serializable representation of the preprocessor."""
        return asdict(self)


def validate_feature_columns(frame: pd.DataFrame, features: list[str]) -> None:
    """Ensure all requested features are available."""
    missing = [feature for feature in features if feature not in frame.columns]
    if missing:
        raise KeyError(f"Missing configured feature columns: {missing}")


def fit_feature_preprocessor(
    train_frame: pd.DataFrame,
    features: list[str],
    config: PreprocessingConfig,
) -> FeaturePreprocessor:
    """Fit preprocessing parameters on the training split only."""
    validate_feature_columns(train_frame, features)
    numeric = train_frame.loc[:, features].apply(pd.to_numeric, errors="coerce")
    if config.replace_infinite_with_nan:
        numeric = numeric.replace([np.inf, -np.inf], np.nan)

    impute_values: dict[str, float] = {}
    if config.missing_value_strategy == "impute_median":
        if config.impute_strategy != "median":
            raise ValueError(f"Unsupported impute_strategy '{config.impute_strategy}'. Supported: median.")
        medians = numeric.median(axis=0, skipna=True)
        missing_medians = medians[medians.isna()]
        if not missing_medians.empty:
            raise ValueError(
                "Unable to compute medians for features containing only NaN values: "
                f"{list(missing_medians.index)}"
            )
        impute_values = {feature: float(value) for feature, value in medians.items()}

    return FeaturePreprocessor(
        features=list(features),
        replace_infinite_with_nan=config.replace_infinite_with_nan,
        missing_value_strategy=config.missing_value_strategy,
        impute_strategy=config.impute_strategy,
        impute_values=impute_values,
    )
