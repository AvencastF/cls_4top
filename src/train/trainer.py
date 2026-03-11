"""Training and evaluation orchestration."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any

import yaml

from src.config import ExperimentConfig
from src.data.dataset_builder import DatasetCollection, build_dataset_collection, summarize_frame
from src.data.features import FeaturePreprocessor, fit_feature_preprocessor
from src.data.splits import DatasetSplit, train_validation_split
from src.data.weights import apply_training_class_balance, weighted_yields_by_class
from src.evaluation.metrics import compute_basic_frame_summary, compute_confusion_matrix_summary, compute_roc_metrics
from src.logging_utils import get_logger
from src.models import create_model
from src.models.base import BaseClassifierModel
from src.plotting.confusion import plot_confusion_summary
from src.plotting.input_dqm import plot_input_dqm
from src.plotting.roc import plot_roc_summary
from src.plotting.scores import plot_score_distributions

LOGGER = get_logger(__name__)


@dataclass(frozen=True)
class PreparedData:
    """Prepared train/validation data and summaries."""

    collection: DatasetCollection
    split: DatasetSplit
    preprocessor: FeaturePreprocessor
    evaluation_frames: dict[str, Any]
    summary: dict[str, Any]


def _save_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")


def _save_yaml(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")


def _save_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def dataset_summary_text(summary: dict[str, Any]) -> str:
    lines = ["Dataset Summary", "===============", ""]
    lines.append(f"Tree name: {summary['tree_name']}")
    lines.append(f"Files: {summary['n_files']}")
    lines.append(f"Events before selection: {summary['n_events_before_selection']}")
    lines.append(f"Events loaded: {summary['n_events_loaded']}")
    lines.append("")
    lines.append("Training region")
    lines.append("---------------")
    lines.append(f"Events: {summary['training_region']['events']}")
    for class_name, count in summary["training_region"]["counts_by_class"].items():
        weight = summary["training_region"]["weighted_yields_by_class"][class_name]
        lines.append(f"{class_name}: count={count}, weighted={weight:.6f}")
    lines.append("")
    lines.append("Train/validation split")
    lines.append("----------------------")
    for split_name in ("train", "validation"):
        split_summary = summary["split"][split_name]
        lines.append(f"{split_name}: events={split_summary['events']}")
        for class_name, count in split_summary["counts_by_class"].items():
            weight = split_summary["weighted_yields_by_class"][class_name]
            lines.append(f"  {class_name}: count={count}, weighted={weight:.6f}")
    class_balance = summary.get("class_balance", {})
    if class_balance:
        lines.append("")
        lines.append("Training Weight Balance")
        lines.append("-----------------------")
        lines.append(f"Mode: {class_balance.get('mode')}")
        if class_balance.get("formula"):
            lines.append(f"Formula: {class_balance['formula']}")
        if class_balance.get("reference_basis"):
            lines.append(f"Reference basis: {class_balance['reference_basis']}")
        if class_balance.get("reference_values_by_class"):
            lines.append("Reference values by class:")
            for class_name, value in class_balance["reference_values_by_class"].items():
                lines.append(f"  {class_name}: {value:.6f}")
        if class_balance.get("multipliers_by_class"):
            lines.append("Per-class multipliers:")
            for class_name, factor in class_balance["multipliers_by_class"].items():
                lines.append(f"  {class_name}: {factor:.6f}")
        if class_balance.get("weight_sums_before"):
            lines.append("Training-weight sums before balancing:")
            for class_name, value in class_balance["weight_sums_before"].items():
                lines.append(f"  {class_name}: {value:.6f}")
        if class_balance.get("weight_sums_after"):
            lines.append("Training-weight sums after balancing:")
            for class_name, value in class_balance["weight_sums_after"].items():
                lines.append(f"  {class_name}: {value:.6f}")
    training_weights = summary.get("training_weights", {})
    if training_weights:
        lines.append("")
        lines.append("Effective Training Weights")
        lines.append("--------------------------")
        for split_name in ("train", "validation"):
            split_weights = training_weights.get(split_name)
            if not split_weights:
                continue
            lines.append(f"{split_name}:")
            for class_name, value in split_weights["sum_training_weight_by_class"].items():
                lines.append(f"  {class_name}: {value:.6f}")
    return "\n".join(lines)


def _training_weight_summary(frame, class_names):
    """Summarize effective training weights for a frame."""
    sums = weighted_yields_by_class(frame, weight_column="training_weight")
    return {
        "sum_training_weight_by_class": {
            class_name: float(sums.get(class_name, 0.0)) for class_name in class_names
        }
    }


def write_dataset_summary(output_dir: Path, summary: dict[str, Any]) -> None:
    """Write dataset summary files under an output directory."""
    _save_json(output_dir / "dataset_summary.json", summary)
    _save_yaml(output_dir / "dataset_summary.yaml", summary)
    _save_text(output_dir / "dataset_summary.txt", dataset_summary_text(summary))


def prepare_training_data(config: ExperimentConfig) -> PreparedData:
    """Build dataset, split it, and fit preprocessing."""
    LOGGER.info("Preparing dataset for training.")
    collection = build_dataset_collection(config)
    class_names = collection.label_mapping.class_names
    LOGGER.info(
        "Splitting training region with train_fraction=%.3f, stratify=%s, shuffle=%s, seed=%d",
        config.split.train_fraction,
        config.split.stratify,
        config.split.shuffle,
        config.split.random_seed,
    )
    train_raw, validation_raw = train_validation_split(
        collection.training_frame,
        train_fraction=config.split.train_fraction,
        random_seed=config.split.random_seed,
        stratify=config.split.stratify,
        shuffle=config.split.shuffle,
    )
    LOGGER.info("Split complete: train=%d events, validation=%d events", len(train_raw), len(validation_raw))

    LOGGER.info("Fitting feature preprocessor on %d features.", len(collection.features))
    preprocessor = fit_feature_preprocessor(train_raw, collection.features, config.preprocessing)
    train_clean, train_preproc_summary = preprocessor.transform(train_raw)
    validation_clean, validation_preproc_summary = preprocessor.transform(validation_raw)
    LOGGER.info(
        "Preprocessing complete. Train removed=%d, validation removed=%d",
        train_preproc_summary["rows_removed"],
        validation_preproc_summary["rows_removed"],
    )
    if train_clean.empty:
        raise ValueError("Training split is empty after preprocessing. Adjust selections or missing-value handling.")
    if validation_clean.empty:
        raise ValueError("Validation split is empty after preprocessing. Adjust selections or missing-value handling.")
    train_clean, class_balance_summary = apply_training_class_balance(
        train_clean,
        mode=config.weights.training.class_balance_mode,
    )
    if class_balance_summary["mode"] != "none":
        LOGGER.info(
            (
                "Applied training class balancing: mode=%s, basis=%s, formula='%s', "
                "reference_values=%s, multipliers=%s"
            ),
            class_balance_summary["mode"],
            class_balance_summary.get("reference_basis"),
            class_balance_summary["formula"],
            class_balance_summary.get("reference_values_by_class", {}),
            class_balance_summary["multipliers_by_class"],
        )
    else:
        LOGGER.info("Training class balancing disabled.")

    evaluation_frames: dict[str, Any] = {}
    evaluation_preprocessing_summary: dict[str, Any] = {}
    for name, frame in collection.evaluation_frames.items():
        LOGGER.info("Preprocessing evaluation region '%s' with %d events.", name, len(frame))
        evaluation_frames[name], evaluation_preprocessing_summary[name] = preprocessor.transform(frame)
        LOGGER.info(
            "Evaluation region '%s' ready: %d events after preprocessing.",
            name,
            len(evaluation_frames[name]),
        )

    missing_classes = sorted(set(range(len(class_names))) - set(train_clean["class_id"].unique()))
    if missing_classes:
        missing_names = [class_names[class_id] for class_id in missing_classes]
        raise ValueError(
            "After preprocessing, the training split is missing classes: "
            f"{missing_names}. Adjust selections or missing-value handling."
        )

    split = DatasetSplit(
        train_frame=train_clean,
        validation_frame=validation_clean,
        features=collection.features,
        class_names=class_names,
    )
    summary = dict(collection.summary)
    summary["preprocessing"] = {
        "strategy": preprocessor.to_dict(),
        "train": train_preproc_summary,
        "validation": validation_preproc_summary,
        "evaluation_regions": evaluation_preprocessing_summary,
    }
    summary["class_balance"] = class_balance_summary
    summary["split"] = {
        "train": summarize_frame(train_clean, class_names),
        "validation": summarize_frame(validation_clean, class_names),
    }
    summary["training_weights"] = {
        "train": _training_weight_summary(train_clean, class_names),
        "validation": _training_weight_summary(validation_clean, class_names),
        "evaluation_regions": {
            name: _training_weight_summary(frame, class_names) for name, frame in evaluation_frames.items()
        },
    }
    LOGGER.info("Prepared data summary ready.")
    return PreparedData(
        collection=collection,
        split=split,
        preprocessor=preprocessor,
        evaluation_frames=evaluation_frames,
        summary=summary,
    )


def _attach_scores(frame, scores, class_names):
    scored = frame.copy()
    for class_index, class_name in enumerate(class_names):
        scored[f"score_{class_name}"] = scores[:, class_index]
    scored["predicted_class_id"] = scores.argmax(axis=1)
    scored["predicted_class_name"] = scored["predicted_class_id"].map({i: name for i, name in enumerate(class_names)})
    return scored


def _evaluate_scored_frame(
    frame,
    y_true,
    class_names,
    sample_weight,
    scores,
    average_modes,
):
    """Compute evaluation payload for a scored frame."""
    scored_frame = _attach_scores(frame, scores, class_names)
    roc_metrics, roc_curves = compute_roc_metrics(
        y_true,
        scores,
        class_names,
        sample_weight=sample_weight,
        average_modes=average_modes,
    )
    confusion = compute_confusion_matrix_summary(
        y_true,
        scored_frame["predicted_class_id"].to_numpy(dtype=int),
        class_names,
        sample_weight=sample_weight,
    )
    summary = compute_basic_frame_summary(scored_frame, class_names)
    return scored_frame, summary, roc_metrics, roc_curves, confusion


def evaluate_with_model(
    model: BaseClassifierModel,
    prepared: PreparedData,
    output_dir: Path,
    config: ExperimentConfig,
) -> dict[str, Any]:
    """Run post-training evaluation and save plots plus metrics."""
    class_names = prepared.split.class_names
    LOGGER.info("Predicting scores for training split (%d events).", len(prepared.split.train_frame))
    train_scores = model.predict_proba(prepared.split.X_train)
    LOGGER.info("Predicting scores for validation split (%d events).", len(prepared.split.validation_frame))
    validation_scores = model.predict_proba(prepared.split.X_validation)

    average_modes = tuple(config.evaluation.roc_average_modes)
    train_scored, train_summary, roc_train_metrics, roc_train_curves, train_confusion = _evaluate_scored_frame(
        prepared.split.train_frame,
        prepared.split.y_train,
        class_names,
        prepared.split.event_w_train,
        train_scores,
        average_modes,
    )
    validation_scored, validation_summary, roc_validation_metrics, roc_validation_curves, validation_confusion = _evaluate_scored_frame(
        prepared.split.validation_frame,
        prepared.split.y_validation,
        class_names,
        prepared.split.event_w_validation,
        validation_scores,
        average_modes,
    )

    metrics_payload: dict[str, Any] = {
        "train": train_summary,
        "validation": validation_summary,
        "evaluation_regions": {},
        "roc": {},
        "confusion_matrix": {},
        "training_weights": {
            "class_balance": prepared.summary.get("class_balance", {}),
            "train": prepared.summary.get("training_weights", {}).get("train", {}),
            "validation": prepared.summary.get("training_weights", {}).get("validation", {}),
            "evaluation_regions": prepared.summary.get("training_weights", {}).get("evaluation_regions", {}),
        },
    }

    LOGGER.info("Computing ROC metrics.")
    metrics_payload["roc"]["train"] = roc_train_metrics
    metrics_payload["roc"]["validation"] = roc_validation_metrics
    metrics_payload["confusion_matrix"]["train"] = train_confusion
    metrics_payload["confusion_matrix"]["validation"] = validation_confusion
    LOGGER.info("Computed ROC metrics and confusion matrices.")

    plot_frames = {"train": train_scored, "validation": validation_scored}
    training_plot_dir = output_dir / "plots" / "training_region"
    LOGGER.info("Generating training-region score plots.")
    plot_score_distributions(
        plot_frames,
        class_names,
        training_plot_dir / "scores",
        config.plots.scores,
        style=config.plots.style,
    )
    LOGGER.info("Generating training-region ROC plot.")
    plot_roc_summary(
        {"train": roc_train_curves, "validation": roc_validation_curves},
        training_plot_dir / "roc",
        style=config.plots.style,
    )
    LOGGER.info("Generating training-region confusion matrix plots.")
    plot_confusion_summary(
        metrics_payload["confusion_matrix"],
        class_names,
        training_plot_dir / "confusion",
        style=config.plots.style,
    )

    for region_name, frame in prepared.evaluation_frames.items():
        if frame.empty:
            LOGGER.info("Evaluation region '%s' is empty after preprocessing. Skipping score prediction.", region_name)
            metrics_payload["evaluation_regions"][region_name] = {
                "summary": compute_basic_frame_summary(frame, class_names),
                "roc": None,
                "confusion_matrix": None,
            }
        else:
            LOGGER.info("Predicting scores for evaluation region '%s' (%d events).", region_name, len(frame))
            scores = model.predict_proba(frame.loc[:, prepared.split.features].to_numpy(dtype=float))
            (
                scored_frame,
                region_summary,
                region_roc_metrics,
                region_roc_curves,
                region_confusion,
            ) = _evaluate_scored_frame(
                frame,
                frame["class_id"].to_numpy(dtype=int),
                class_names,
                frame["event_weight"].to_numpy(dtype=float),
                scores,
                average_modes,
            )
            metrics_payload["evaluation_regions"][region_name] = {
                "summary": region_summary,
                "roc": region_roc_metrics,
                "confusion_matrix": region_confusion,
            }
            region_plot_dir = output_dir / "plots" / "evaluation_regions" / region_name
            LOGGER.info("Generating plots for evaluation region '%s'.", region_name)
            plot_score_distributions(
                {"region": scored_frame},
                class_names,
                region_plot_dir / "scores",
                config.plots.scores,
                style=config.plots.style,
            )
            plot_roc_summary(
                {"region": region_roc_curves},
                region_plot_dir / "roc",
                style=config.plots.style,
            )
            plot_confusion_summary(
                {"region": region_confusion},
                class_names,
                region_plot_dir / "confusion",
                style=config.plots.style,
            )

    LOGGER.info("Writing evaluation metrics to %s", output_dir / "metrics")
    _save_json(output_dir / "metrics" / "metrics.json", metrics_payload)
    _save_yaml(output_dir / "metrics" / "metrics.yaml", metrics_payload)
    LOGGER.info("Evaluation complete.")
    return metrics_payload


def train_from_config(config: ExperimentConfig) -> dict[str, Any]:
    """End-to-end training entry point."""
    LOGGER.info("Starting train command.")
    prepared = prepare_training_data(config)
    output_dir = config.run.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    config_dict = config.to_dict()

    LOGGER.info("Writing config snapshot and dataset summary to %s", output_dir)
    _save_json(output_dir / "config_snapshot.json", config_dict)
    _save_yaml(output_dir / "config_snapshot.yaml", config_dict)
    write_dataset_summary(output_dir / "dataset", prepared.summary)
    LOGGER.info("Generating pre-training input DQM plots.")
    plot_input_dqm(
        prepared.split.train_frame,
        prepared.split.validation_frame,
        prepared.split.features,
        prepared.split.class_names,
        output_dir / "plots" / "input_dqm",
        config.plots.input,
        style=config.plots.style,
    )

    LOGGER.info("Creating model backend '%s'.", config.model.backend)
    model = create_model(config.model, prepared.split.features, prepared.split.class_names)
    LOGGER.info("Beginning model fit.")
    fit_metadata = model.fit(
        prepared.split.X_train,
        prepared.split.y_train,
        sample_weight=prepared.split.w_train,
        X_validation=prepared.split.X_validation,
        y_validation=prepared.split.y_validation,
        validation_sample_weight=prepared.split.w_validation,
    )
    LOGGER.info("Saving trained model artifact.")
    model.save(
        output_dir / "model",
        extra_metadata={
            "fit_metadata": fit_metadata,
            "preprocessor": prepared.preprocessor.to_dict(),
            "label_mapping": prepared.collection.label_mapping.class_to_id,
            "training_weights": prepared.summary.get("training_weights", {}),
            "class_balance": prepared.summary.get("class_balance", {}),
        },
    )
    LOGGER.info("Beginning post-training evaluation.")
    evaluation_metrics = evaluate_with_model(model, prepared, output_dir, config)
    LOGGER.info("Training complete. Outputs written to %s", output_dir)
    return {
        "output_dir": str(output_dir),
        "fit_metadata": fit_metadata,
        "metrics": evaluation_metrics,
    }
