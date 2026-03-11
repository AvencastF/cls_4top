"""Metrics for multiclass classifier evaluation."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


def _import_sklearn_metrics() -> Any:
    try:
        from sklearn.metrics import confusion_matrix, roc_auc_score, roc_curve
    except ModuleNotFoundError as error:
        raise ModuleNotFoundError(
            "scikit-learn is required for evaluation metrics. Install dependencies from requirements.txt."
        ) from error
    return {"confusion_matrix": confusion_matrix, "roc_auc_score": roc_auc_score, "roc_curve": roc_curve}


def compute_basic_frame_summary(frame: pd.DataFrame, class_names: list[str]) -> dict[str, Any]:
    """Return counts and weighted yields for a dataframe."""
    counts = frame["class_name"].value_counts().to_dict() if not frame.empty else {}
    weighted = frame.groupby("class_name", sort=False)["event_weight"].sum().to_dict() if not frame.empty else {}
    return {
        "events": int(len(frame)),
        "counts_by_class": {class_name: int(counts.get(class_name, 0)) for class_name in class_names},
        "weighted_yields_by_class": {class_name: float(weighted.get(class_name, 0.0)) for class_name in class_names},
    }


def compute_roc_metrics(
    y_true: np.ndarray,
    y_score: np.ndarray,
    class_names: list[str],
    sample_weight: np.ndarray | None = None,
    average_modes: tuple[str, ...] = ("macro", "weighted"),
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Compute one-vs-rest ROC curves and AUC values."""
    metrics_api = _import_sklearn_metrics()
    roc_auc_score = metrics_api["roc_auc_score"]
    roc_curve = metrics_api["roc_curve"]

    n_classes = len(class_names)
    one_hot = np.eye(n_classes, dtype=int)[y_true]
    per_class_metrics: dict[str, Any] = {}
    per_class_curves: dict[str, Any] = {}

    for class_id, class_name in enumerate(class_names):
        target = one_hot[:, class_id]
        if len(np.unique(target)) < 2:
            per_class_metrics[class_name] = None
            per_class_curves[class_name] = None
            continue
        fpr, tpr, _ = roc_curve(target, y_score[:, class_id], sample_weight=sample_weight)
        auc = roc_auc_score(target, y_score[:, class_id], sample_weight=sample_weight)
        per_class_metrics[class_name] = float(auc)
        per_class_curves[class_name] = {
            "fpr": fpr.astype(float).tolist(),
            "tpr": tpr.astype(float).tolist(),
            "auc": float(auc),
        }

    aggregate: dict[str, Any] = {"per_class_auc": per_class_metrics}
    for average in average_modes:
        try:
            aggregate[f"{average}_auc"] = float(
                roc_auc_score(one_hot, y_score, average=average, multi_class="ovr", sample_weight=sample_weight)
            )
        except ValueError:
            aggregate[f"{average}_auc"] = None
    return aggregate, {"per_class": per_class_curves}


def compute_confusion_matrix_summary(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: list[str],
    sample_weight: np.ndarray | None = None,
) -> dict[str, Any]:
    """Compute weighted-yield and row-normalized confusion matrices."""
    metrics_api = _import_sklearn_metrics()
    confusion_matrix = metrics_api["confusion_matrix"]

    labels = list(range(len(class_names)))
    weighted_yields = confusion_matrix(y_true, y_pred, labels=labels, sample_weight=sample_weight).astype(float)
    row_sums = weighted_yields.sum(axis=1, keepdims=True)
    row_normalized = np.divide(
        weighted_yields,
        row_sums,
        out=np.zeros_like(weighted_yields, dtype=float),
        where=row_sums > 0,
    )
    return {
        "labels": list(class_names),
        "weighted_yields": weighted_yields.tolist(),
        "row_normalized": row_normalized.tolist(),
    }
