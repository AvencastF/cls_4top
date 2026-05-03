"""Dataset assembly for classification workflows."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import pandas as pd

from src.config import ExperimentConfig
from src.data.labels import LabelMapping, add_label_ids, build_label_mapping
from src.data.selections import apply_selection, extract_branch_names
from src.data.tabular_features import (
    add_tabular_features,
    has_engineered_tabular_features,
    required_tabular_branches,
    validate_no_truth_branches,
    validate_tabular_columns,
)
from src.data.weights import build_weight_columns, ensure_finite_weights, weighted_yields_by_class
from src.logging_utils import get_logger
from src.root_io.discover import discover_root_files
from src.root_io.metadata import build_class_names, parse_file_metadata
from src.root_io.root_reader import read_root_file

LOGGER = get_logger(__name__)


@dataclass(frozen=True)
class DatasetCollection:
    """Selected dataset plus metadata required for training and evaluation."""

    events: pd.DataFrame
    training_frame: pd.DataFrame
    evaluation_frames: dict[str, pd.DataFrame]
    features: list[str]
    label_mapping: LabelMapping
    file_summaries: list[dict[str, Any]]
    summary: dict[str, Any]


def _unique_preserving_order(values: list[str]) -> list[str]:
    ordered: list[str] = []
    seen: set[str] = set()
    for value in values:
        if value not in seen:
            ordered.append(value)
            seen.add(value)
    return ordered


def summarize_frame(frame: pd.DataFrame, class_names: list[str]) -> dict[str, Any]:
    """Create a compact dataset summary for a selection."""
    counts = frame["class_name"].value_counts().to_dict() if not frame.empty else {}
    weighted_yields = weighted_yields_by_class(frame)
    ordered_counts = {class_name: int(counts.get(class_name, 0)) for class_name in class_names}
    ordered_weighted = {class_name: float(weighted_yields.get(class_name, 0.0)) for class_name in class_names}
    return {
        "events": int(len(frame)),
        "counts_by_class": ordered_counts,
        "weighted_yields_by_class": ordered_weighted,
    }


def _selection_branches(config: ExperimentConfig) -> list[str]:
    required = extract_branch_names(config.dataset.training_selection)
    for expression in config.dataset.evaluation_selections.values():
        required |= extract_branch_names(expression)
    required.add(config.weights.branch)
    return sorted(required)


def _requested_tabular_columns(config: ExperimentConfig) -> list[str]:
    requested = list(config.dataset.features)
    requested.extend(_selection_branches(config))
    return _unique_preserving_order(requested)


def _backend_required_branches(config: ExperimentConfig) -> list[str]:
    if config.model.backend.lower() != "evenet":
        return []
    from src.data.evenet_features import required_evenet_branches

    return required_evenet_branches(config.model.params)


def build_dataset_collection(config: ExperimentConfig) -> DatasetCollection:
    """Read ROOT files, assign metadata, and build selected dataframes."""
    backend = config.model.backend.lower()
    features = list(config.dataset.features)
    if backend == "xgboost":
        tabular_columns = _requested_tabular_columns(config)
        validate_tabular_columns(tabular_columns)
        required_branches = required_tabular_branches(tabular_columns)
        allow_vector_branches = has_engineered_tabular_features(tabular_columns)
    else:
        tabular_columns = []
        required_branches = _unique_preserving_order(features + _selection_branches(config) + _backend_required_branches(config))
        allow_vector_branches = True
    validate_no_truth_branches(required_branches, context=f"{backend} input branches")
    file_paths = discover_root_files(config.dataset.root_dir, config.dataset.file_pattern)
    LOGGER.info(
        "Discovered %d ROOT files under %s. Reading %d required branches.",
        len(file_paths),
        config.dataset.root_dir,
        len(required_branches),
    )

    frames: list[pd.DataFrame] = []
    file_summaries: list[dict[str, Any]] = []
    resolved_tree_name: str | None = config.dataset.tree_name

    for path in file_paths:
        metadata = parse_file_metadata(path, config.dataset.metadata)
        if metadata is None:
            continue
        LOGGER.info("Reading %s", path.name)
        read_result = read_root_file(
            path,
            resolved_tree_name,
            required_branches,
            allow_vector_branches=allow_vector_branches,
        )
        resolved_tree_name = read_result.tree_name
        frame = read_result.frame.copy()
        if backend == "xgboost":
            frame = add_tabular_features(frame, tabular_columns)
        frame["file_path"] = str(path)
        frame["file_name"] = metadata.file_name
        frame["process"] = metadata.process
        frame["dsid"] = metadata.dsid
        frame["campaign"] = metadata.campaign
        frame["sample_name"] = metadata.sample_name
        frame["class_name"] = metadata.class_name
        for key, value in metadata.extras.items():
            frame[f"meta_{key}"] = value
        frames.append(frame)
        file_summaries.append(
            {
                "file_path": str(path),
                "file_name": metadata.file_name,
                "tree_name": read_result.tree_name,
                "process": metadata.process,
                "dsid": metadata.dsid,
                "campaign": metadata.campaign,
                "sample_name": metadata.sample_name,
                "class_name": metadata.class_name,
                "events_before_selection": read_result.num_entries,
            }
        )

    if not frames:
        raise RuntimeError(
            f"No labelled ROOT files were found under {config.dataset.root_dir}. "
            "Check dataset.root_dir, metadata.filename_patterns, and class mapping rules."
        )

    events = pd.concat(frames, ignore_index=True)
    class_names = build_class_names(config.dataset.metadata)
    LOGGER.info(
        "Loaded %d events from %d labelled files. Active classes: %s",
        len(events),
        len(file_summaries),
        ", ".join(class_names),
    )
    label_mapping = build_label_mapping(class_names)
    events = add_label_ids(events, label_mapping)
    events = build_weight_columns(events, config.weights)
    events = ensure_finite_weights(events)
    LOGGER.info("After weight construction and finite-weight filtering: %d events remain.", len(events))

    training_frame = apply_selection(events, config.dataset.training_selection)
    evaluation_frames = {
        name: apply_selection(events, expression)
        for name, expression in config.dataset.evaluation_selections.items()
    }
    LOGGER.info(
        "Training selection kept %d events. Evaluation regions: %s",
        len(training_frame),
        ", ".join(f"{name}={len(frame)}" for name, frame in evaluation_frames.items()) or "none",
    )

    file_event_counts = training_frame["file_path"].value_counts().to_dict()
    for summary in file_summaries:
        summary["events_after_training_selection"] = int(file_event_counts.get(summary["file_path"], 0))

    dataset_summary = {
        "tree_name": resolved_tree_name,
        "n_files": len(file_summaries),
        "n_events_before_selection": int(sum(item["events_before_selection"] for item in file_summaries)),
        "n_events_loaded": int(len(events)),
        "training_selection": config.dataset.training_selection,
        "training_region": summarize_frame(training_frame, class_names),
        "evaluation_regions": {
            name: summarize_frame(frame, class_names) for name, frame in evaluation_frames.items()
        },
    }

    return DatasetCollection(
        events=events,
        training_frame=training_frame,
        evaluation_frames=evaluation_frames,
        features=features,
        label_mapping=label_mapping,
        file_summaries=file_summaries,
        summary=dataset_summary,
    )
