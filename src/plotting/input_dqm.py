"""Input feature DQM plots."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.config import InputPlotConfig
from src.logging_utils import get_logger
from src.plotting.utils import (
    apply_split_grouped_legend,
    compute_histogram,
    discrete_integer_bins,
    import_pyplot,
    prepare_output_path,
    safe_feature_range,
)

LOGGER = get_logger(__name__)


def _feature_bins(
    train_frame: pd.DataFrame,
    validation_frame: pd.DataFrame,
    feature: str,
    config: InputPlotConfig,
) -> tuple[np.ndarray, np.ndarray | None]:
    values = np.concatenate(
        [
            train_frame[feature].to_numpy(dtype=float, copy=False),
            validation_frame[feature].to_numpy(dtype=float, copy=False),
        ]
    )
    discrete_bins, discrete_ticks = discrete_integer_bins(values)
    if discrete_bins is not None:
        return discrete_bins, discrete_ticks

    if config.range_mode == "percentile":
        low, high = safe_feature_range(values, config.percentiles)
    else:
        finite = values[np.isfinite(values)]
        low = float(np.min(finite)) if finite.size else 0.0
        high = float(np.max(finite)) if finite.size else 1.0
    return np.linspace(low, high, config.bins + 1), None


def plot_input_dqm(
    train_frame: pd.DataFrame,
    validation_frame: pd.DataFrame,
    features: list[str],
    class_names: list[str],
    output_dir: Path,
    config: InputPlotConfig,
    style: str = "default",
) -> None:
    """Produce train-vs-validation input distributions for each feature."""
    plt = import_pyplot()
    plt.style.use(style)
    colors = plt.rcParams["axes.prop_cycle"].by_key().get("color", [])
    LOGGER.info("Writing input DQM plots for %d features to %s", len(features), output_dir)
    for feature_index, feature in enumerate(features, start=1):
        LOGGER.info("Input DQM %d/%d: %s", feature_index, len(features), feature)
        bins, discrete_ticks = _feature_bins(train_frame, validation_frame, feature, config)
        figure, axis = plt.subplots(figsize=(7.5, 5.0))
        for class_index, class_name in enumerate(class_names):
            color = colors[class_index % len(colors)] if colors else None
            train_subset = train_frame.loc[train_frame["class_name"] == class_name]
            validation_subset = validation_frame.loc[validation_frame["class_name"] == class_name]
            if not train_subset.empty:
                centers, hist = compute_histogram(
                    train_subset[feature].to_numpy(dtype=float),
                    train_subset["event_weight"].to_numpy(dtype=float),
                    bins,
                    density=config.density,
                )
                axis.step(centers, hist, where="mid", color=color, linewidth=1.8, label=f"{class_name} train")
            if not validation_subset.empty:
                centers, hist = compute_histogram(
                    validation_subset[feature].to_numpy(dtype=float),
                    validation_subset["event_weight"].to_numpy(dtype=float),
                    bins,
                    density=config.density,
                )
                axis.plot(
                    centers,
                    hist,
                    linestyle="none",
                    marker="o",
                    markersize=3.0,
                    color=color,
                    label=f"{class_name} val",
                )
        axis.set_xlabel(feature)
        axis.set_ylabel("Density" if config.density else "Weighted events")
        if discrete_ticks is not None:
            axis.set_xticks(discrete_ticks)
            axis.set_xlim(float(bins[0]), float(bins[-1]))
        axis.set_title(f"Train vs validation DQM: {feature}")
        apply_split_grouped_legend(axis, fontsize=8)
        axis.grid(alpha=0.25)
        output_path = output_dir / f"{feature}.png"
        prepare_output_path(output_path)
        figure.tight_layout()
        figure.savefig(output_path, dpi=150)
        plt.close(figure)
    LOGGER.info("Finished input DQM plots.")
