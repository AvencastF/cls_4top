"""ROC curve plots."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from src.logging_utils import get_logger
from src.plotting.utils import import_pyplot, prepare_output_path

LOGGER = get_logger(__name__)


def plot_roc_summary(
    curves_by_split: dict[str, dict[str, dict[str, Any]]],
    output_dir: Path,
    style: str = "default",
) -> None:
    """Plot ROC curves for one or more scored splits."""
    plt = import_pyplot()
    plt.style.use(style)
    colors = plt.rcParams["axes.prop_cycle"].by_key().get("color", [])
    LOGGER.info("Writing ROC plot to %s", output_dir)
    figure, axis = plt.subplots(figsize=(7.5, 5.0))
    split_styles = {"train": "-", "validation": "--"}
    split_names = list(curves_by_split.keys())
    single_split = len(split_names) == 1

    class_names: list[str] = []
    for curve_payload in curves_by_split.values():
        for class_name in curve_payload.get("per_class", {}).keys():
            if class_name not in class_names:
                class_names.append(class_name)

    for class_index, class_name in enumerate(class_names):
        color = colors[class_index % len(colors)] if colors else None
        for split_name in split_names:
            values = curves_by_split.get(split_name, {}).get("per_class", {}).get(class_name)
            if not values:
                continue
            auc = values.get("auc")
            split_label = "val" if split_name == "validation" else split_name
            label = (
                f"{class_name} (AUC={auc:.4f})"
                if single_split and auc is not None
                else f"{class_name} {split_label} (AUC={auc:.4f})"
                if auc is not None
                else class_name
                if single_split
                else f"{class_name} {split_label}"
            )
            axis.plot(
                values["fpr"],
                values["tpr"],
                color=color,
                linewidth=1.8,
                linestyle=split_styles.get(split_name, "-"),
                label=label,
            )

    axis.plot([0.0, 1.0], [0.0, 1.0], linestyle=":", color="black", linewidth=1.0)
    axis.set_xlabel("False positive rate")
    axis.set_ylabel("True positive rate")
    axis.set_title(
        f"One-vs-rest ROC curves: {split_names[0]}" if single_split else "One-vs-rest ROC curves: train vs validation"
    )
    axis.legend(fontsize=8, ncol=1 if single_split else 2)
    axis.grid(alpha=0.25)
    output_path = output_dir / ("roc.png" if single_split else "roc_train_validation.png")
    prepare_output_path(output_path)
    figure.tight_layout()
    figure.savefig(output_path, dpi=150)
    plt.close(figure)
    LOGGER.info("Finished ROC plot.")
