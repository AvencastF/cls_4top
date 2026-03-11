"""Confusion matrix plots."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from src.logging_utils import get_logger
from src.plotting.utils import import_pyplot, prepare_output_path

LOGGER = get_logger(__name__)


def _plot_matrix(
    matrix: np.ndarray,
    class_names: list[str],
    output_path: Path,
    title: str,
    style: str,
    is_normalized: bool,
) -> None:
    plt = import_pyplot()
    plt.style.use(style)

    figure, axis = plt.subplots(figsize=(6.5, 5.5))
    image = axis.imshow(matrix, cmap="Blues", aspect="auto")
    figure.colorbar(image, ax=axis, fraction=0.046, pad=0.04)

    tick_positions = np.arange(len(class_names))
    axis.set_xticks(tick_positions)
    axis.set_yticks(tick_positions)
    axis.set_xticklabels(class_names, rotation=30, ha="right")
    axis.set_yticklabels(class_names)
    axis.set_xlabel("Predicted class")
    axis.set_ylabel("True class")
    axis.set_title(title)

    threshold = float(np.nanmax(matrix) * 0.5) if matrix.size else 0.0
    for row_index in range(matrix.shape[0]):
        for column_index in range(matrix.shape[1]):
            value = matrix[row_index, column_index]
            text = f"{value:.2f}" if is_normalized else f"{value:.1f}"
            color = "white" if value > threshold else "black"
            axis.text(column_index, row_index, text, ha="center", va="center", color=color, fontsize=9)

    prepare_output_path(output_path)
    figure.tight_layout()
    figure.savefig(output_path, dpi=150)
    plt.close(figure)


def plot_confusion_summary(
    confusion_by_split: dict[str, dict[str, object]],
    class_names: list[str],
    output_dir: Path,
    style: str = "default",
) -> None:
    """Plot confusion matrices for one or more scored splits."""
    LOGGER.info("Writing confusion matrices for %d splits to %s", len(confusion_by_split), output_dir)
    single_split = len(confusion_by_split) == 1
    for split_name, payload in confusion_by_split.items():
        LOGGER.info("Confusion matrices for split: %s", split_name)
        weighted_yields = np.asarray(payload["weighted_yields"], dtype=float)
        row_normalized = np.asarray(payload["row_normalized"], dtype=float)
        split_label = "val" if split_name == "validation" else split_name

        _plot_matrix(
            weighted_yields,
            class_names,
            output_dir / ("confusion_weighted.png" if single_split else f"confusion_{split_label}_weighted.png"),
            f"Confusion matrix: {split_label} weighted yields",
            style=style,
            is_normalized=False,
        )
        _plot_matrix(
            row_normalized,
            class_names,
            output_dir
            / ("confusion_row_normalized.png" if single_split else f"confusion_{split_label}_row_normalized.png"),
            f"Confusion matrix: {split_label} row-normalized",
            style=style,
            is_normalized=True,
        )
    LOGGER.info("Finished confusion matrix plots.")
