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


def _bins_from_values(values: np.ndarray, config: InputPlotConfig) -> tuple[np.ndarray, np.ndarray | None]:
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
    return _bins_from_values(values, config)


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


def _particle_feature_values(
    inputs: dict[str, np.ndarray],
    frame: pd.DataFrame,
    class_name: str,
    feature_index: int,
) -> tuple[np.ndarray, np.ndarray]:
    class_mask = frame["class_name"].to_numpy(copy=False) == class_name
    if not np.any(class_mask):
        return np.asarray([], dtype=float), np.asarray([], dtype=float)

    particles = np.asarray(inputs["x"][class_mask, :, feature_index], dtype=float)
    particle_mask = np.asarray(inputs["x_mask"][class_mask], dtype=bool)
    if particles.size == 0 or not np.any(particle_mask):
        return np.asarray([], dtype=float), np.asarray([], dtype=float)

    values = particles[particle_mask]
    event_weights = frame.loc[class_mask, "event_weight"].to_numpy(dtype=float, copy=False)
    repeated_weights = np.repeat(event_weights, particle_mask.sum(axis=1))
    return values, repeated_weights


def _global_feature_values(
    inputs: dict[str, np.ndarray],
    frame: pd.DataFrame,
    class_name: str,
    feature_index: int,
) -> tuple[np.ndarray, np.ndarray]:
    class_mask = frame["class_name"].to_numpy(copy=False) == class_name
    if not np.any(class_mask):
        return np.asarray([], dtype=float), np.asarray([], dtype=float)
    values = np.asarray(inputs["globals"][class_mask, feature_index], dtype=float)
    weights = frame.loc[class_mask, "event_weight"].to_numpy(dtype=float, copy=False)
    return values, weights


def _plot_feature_group(
    train_inputs: dict[str, np.ndarray],
    validation_inputs: dict[str, np.ndarray],
    train_frame: pd.DataFrame,
    validation_frame: pd.DataFrame,
    class_names: list[str],
    feature_names: list[str],
    value_getter,
    output_dir: Path,
    config: InputPlotConfig,
    style: str,
    group_name: str,
) -> None:
    plt = import_pyplot()
    plt.style.use(style)
    colors = plt.rcParams["axes.prop_cycle"].by_key().get("color", [])
    LOGGER.info("Writing EveNet %s DQM plots for %d features to %s", group_name, len(feature_names), output_dir)

    for feature_index, feature_name in enumerate(feature_names, start=1):
        train_by_class = {
            class_name: value_getter(train_inputs, train_frame, class_name, feature_index - 1)
            for class_name in class_names
        }
        validation_by_class = {
            class_name: value_getter(validation_inputs, validation_frame, class_name, feature_index - 1)
            for class_name in class_names
        }
        combined_parts = [
            values
            for values, _ in [*train_by_class.values(), *validation_by_class.values()]
            if values.size
        ]
        combined_values = np.concatenate(combined_parts) if combined_parts else np.asarray([0.0], dtype=float)
        bins, discrete_ticks = _bins_from_values(combined_values, config)
        LOGGER.info("EveNet %s DQM %d/%d: %s", group_name, feature_index, len(feature_names), feature_name)

        figure, axis = plt.subplots(figsize=(7.5, 5.0))
        for class_index, class_name in enumerate(class_names):
            color = colors[class_index % len(colors)] if colors else None
            train_values, train_weights = train_by_class[class_name]
            validation_values, validation_weights = validation_by_class[class_name]
            if train_values.size:
                centers, hist = compute_histogram(train_values, train_weights, bins, density=config.density)
                axis.step(centers, hist, where="mid", color=color, linewidth=1.8, label=f"{class_name} train")
            if validation_values.size:
                centers, hist = compute_histogram(validation_values, validation_weights, bins, density=config.density)
                axis.plot(
                    centers,
                    hist,
                    linestyle="none",
                    marker="o",
                    markersize=3.0,
                    color=color,
                    label=f"{class_name} val",
                )
        axis.set_xlabel(feature_name)
        axis.set_ylabel("Density" if config.density else "Weighted entries")
        if discrete_ticks is not None:
            axis.set_xticks(discrete_ticks)
            axis.set_xlim(float(bins[0]), float(bins[-1]))
        axis.set_title(f"Train vs validation DQM: {group_name}.{feature_name}")
        apply_split_grouped_legend(axis, fontsize=8)
        axis.grid(alpha=0.25)
        output_path = output_dir / f"{feature_name}.png"
        prepare_output_path(output_path)
        figure.tight_layout()
        figure.savefig(output_path, dpi=150)
        plt.close(figure)


def plot_evenet_input_dqm(
    train_inputs: dict[str, np.ndarray],
    validation_inputs: dict[str, np.ndarray],
    train_frame: pd.DataFrame,
    validation_frame: pd.DataFrame,
    class_names: list[str],
    feature_names: dict[str, list[str]],
    output_dir: Path,
    config: InputPlotConfig,
    style: str = "default",
) -> None:
    """Produce train-vs-validation DQM plots for EveNet point-cloud and global inputs."""
    LOGGER.info(
        "Writing EveNet input DQM to %s with train_x=%s, validation_x=%s, train_globals=%s, validation_globals=%s",
        output_dir,
        tuple(train_inputs["x"].shape),
        tuple(validation_inputs["x"].shape),
        tuple(train_inputs["globals"].shape),
        tuple(validation_inputs["globals"].shape),
    )
    _plot_feature_group(
        train_inputs,
        validation_inputs,
        train_frame,
        validation_frame,
        class_names,
        feature_names.get("x", []),
        _particle_feature_values,
        output_dir / "x",
        config,
        style,
        "x",
    )
    _plot_feature_group(
        train_inputs,
        validation_inputs,
        train_frame,
        validation_frame,
        class_names,
        feature_names.get("globals", []),
        _global_feature_values,
        output_dir / "globals",
        config,
        style,
        "globals",
    )
