"""Classifier score plots."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.config import ScorePlotConfig
from src.logging_utils import get_logger
from src.plotting.utils import apply_split_grouped_legend, compact_split_name, compute_histogram, import_pyplot, prepare_output_path

LOGGER = get_logger(__name__)


def _score_bins(config: ScorePlotConfig) -> np.ndarray:
    return np.linspace(0.0, 1.0, config.bins + 1)


def plot_score_distributions(
    frames: dict[str, pd.DataFrame],
    class_names: list[str],
    output_dir: Path,
    config: ScorePlotConfig,
    style: str = "default",
) -> None:
    """Plot classifier node score distributions for each true class and split."""
    plt = import_pyplot()
    plt.style.use(style)
    colors = plt.rcParams["axes.prop_cycle"].by_key().get("color", [])
    bins = _score_bins(config)
    split_styles = {"train": "-", "validation": "none"}
    single_split = len(frames) == 1
    LOGGER.info("Writing score distribution plots for %d output nodes to %s", len(class_names), output_dir)

    for output_index, output_class in enumerate(class_names, start=1):
        LOGGER.info("Score distribution %d/%d: score_%s", output_index, len(class_names), output_class)
        score_column = f"score_{output_class}"
        figure, axis = plt.subplots(figsize=(7.5, 5.0))
        for class_index, true_class in enumerate(class_names):
            color = colors[class_index % len(colors)] if colors else None
            for split_name, frame in frames.items():
                subset = frame.loc[frame["class_name"] == true_class]
                if subset.empty:
                    continue
                centers, hist = compute_histogram(
                    subset[score_column].to_numpy(dtype=float),
                    subset["event_weight"].to_numpy(dtype=float),
                    bins,
                    density=config.density,
                )
                label = true_class if single_split else f"{true_class} {compact_split_name(split_name)}"
                draw_style = "-" if single_split else split_styles.get(split_name, "-")
                if draw_style == "-":
                    axis.step(centers, hist, where="mid", color=color, linewidth=1.8, label=label)
                else:
                    axis.plot(centers, hist, linestyle="none", marker="o", markersize=3.0, color=color, label=label)
        axis.set_xlabel(score_column)
        axis.set_ylabel("Density" if config.density else "Weighted events")
        axis.set_xlim(0.0, 1.0)
        axis.set_title(f"Score distribution: {score_column}")
        apply_split_grouped_legend(axis, fontsize=8)
        axis.grid(alpha=0.25)
        output_path = output_dir / f"{score_column}.png"
        prepare_output_path(output_path)
        figure.tight_layout()
        figure.savefig(output_path, dpi=150)
        plt.close(figure)
    LOGGER.info("Finished score distribution plots.")
