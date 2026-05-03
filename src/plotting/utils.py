"""Shared matplotlib helpers."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np


def import_pyplot() -> Any:
    """Import matplotlib.pyplot lazily."""
    try:
        import matplotlib

        matplotlib.use("Agg", force=True)
        import matplotlib.pyplot as plt
    except ModuleNotFoundError as error:
        raise ModuleNotFoundError(
            "matplotlib is required for plotting. Install dependencies from requirements.txt."
        ) from error
    return plt


def prepare_output_path(path: Path) -> None:
    """Ensure the parent directory exists."""
    path.parent.mkdir(parents=True, exist_ok=True)


def compute_histogram(
    values: np.ndarray,
    weights: np.ndarray,
    bins: np.ndarray,
    density: bool,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute a weighted histogram and bin centers."""
    hist, edges = np.histogram(values, bins=bins, weights=weights, density=density)
    centers = 0.5 * (edges[:-1] + edges[1:])
    return centers, hist


def discrete_integer_bins(
    values: np.ndarray,
    max_span: int = 50,
) -> tuple[np.ndarray | None, np.ndarray | None]:
    """Return integer-aligned bin edges and ticks for discrete variables."""
    finite = np.asarray(values, dtype=float)
    finite = finite[np.isfinite(finite)]
    if finite.size == 0:
        return None, None

    rounded = np.rint(finite)
    if not np.all(np.isclose(finite, rounded, rtol=0.0, atol=1e-9)):
        return None, None

    low = int(np.min(rounded))
    high = int(np.max(rounded))
    if high < low or (high - low) > max_span:
        return None, None

    ticks = np.arange(low, high + 1, dtype=int)
    edges = np.arange(low - 0.5, high + 1.5, 1.0, dtype=float)
    return edges, ticks


def compact_split_name(split_name: str) -> str:
    """Normalize split names for plot labels."""
    return "val" if split_name == "validation" else split_name


def apply_split_grouped_legend(axis: Any, fontsize: int = 8) -> None:
    """Render legend with train entries in one column and validation in another."""
    handles, labels = axis.get_legend_handles_labels()
    if not handles:
        return

    grouped: dict[str, dict[str, tuple[Any, str]]] = {}
    base_order: list[str] = []
    remainder: list[tuple[Any, str]] = []
    for handle, label in zip(handles, labels):
        if label.endswith(" train"):
            base_label = label[: -len(" train")]
            if base_label not in grouped:
                grouped[base_label] = {}
                base_order.append(base_label)
            grouped[base_label]["train"] = (handle, label)
        elif label.endswith(" val"):
            base_label = label[: -len(" val")]
            if base_label not in grouped:
                grouped[base_label] = {}
                base_order.append(base_label)
            grouped[base_label]["val"] = (handle, label)
        else:
            remainder.append((handle, label))

    ordered: list[tuple[Any, str]] = []
    for base_label in base_order:
        for split_name in ("train", "val"):
            entry = grouped[base_label].get(split_name)
            if entry is not None:
                ordered.append(entry)
    ordered.extend(remainder)

    legend_handles = [handle for handle, _ in ordered]
    legend_labels = [label for _, label in ordered]
    has_train = any("train" in split_labels for split_labels in grouped.values())
    has_val = any("val" in split_labels for split_labels in grouped.values())
    ncol = 2 if has_train and has_val else 1
    axis.legend(legend_handles, legend_labels, fontsize=fontsize, ncol=ncol)


def safe_feature_range(values: np.ndarray, percentiles: tuple[float, float]) -> tuple[float, float]:
    """Compute a numerically stable plotting range."""
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return 0.0, 1.0
    low, high = np.percentile(finite, percentiles)
    if low == high:
        padding = 1.0 if low == 0.0 else abs(low) * 0.05
        return float(low - padding), float(high + padding)
    return float(low), float(high)
