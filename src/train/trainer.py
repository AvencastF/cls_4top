"""Training and evaluation orchestration."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import time
from typing import Any

import numpy as np
import pandas as pd
import yaml

from src.config import ExperimentConfig
from src.data.evenet_features import build_evenet_feature_batch, required_evenet_branches, resolve_evenet_input_spec
from src.data.dataset_builder import DatasetCollection, build_dataset_collection, summarize_frame
from src.data.features import FeaturePreprocessor, fit_feature_preprocessor
from src.data.labels import build_label_mapping
from src.data.selections import normalize_selection
from src.data.splits import DatasetSplit, train_validation_split
from src.data.weights import apply_training_class_balance, weighted_yields_by_class
from src.evaluation.metrics import compute_basic_frame_summary, compute_confusion_matrix_summary, compute_roc_metrics
from src.logging_utils import get_logger
from src.models import create_model
from src.models.base import BaseClassifierModel
from src.plotting.confusion import plot_confusion_summary
from src.plotting.input_dqm import plot_evenet_input_dqm, plot_input_dqm
from src.plotting.roc import plot_roc_summary
from src.plotting.scores import plot_score_distributions
from src.root_io.discover import discover_root_files
from src.root_io.metadata import parse_file_metadata

LOGGER = get_logger(__name__)
EVENET_CACHE_VERSION = 3
EVENET_PREPARED_CACHE_FILE = "prepared_data.pt"


@dataclass(frozen=True)
class PreparedData:
    """Prepared train/validation data and summaries."""

    backend: str
    loaded_from_cache: bool
    collection: DatasetCollection
    split: DatasetSplit
    preprocessor: FeaturePreprocessor | None
    model_feature_names: Any
    train_inputs: Any | None
    validation_inputs: Any | None
    evenet_cache_root: Path | None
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


def _identity_preprocessing_summary(frame) -> dict[str, int]:
    return {
        "rows_before": int(len(frame)),
        "rows_after": int(len(frame)),
        "rows_removed": 0,
    }


def _prepare_backend_inputs(config: ExperimentConfig, frame, *, backend: str) -> Any:
    if backend == "xgboost":
        return frame.loc[:, config.dataset.features].to_numpy(dtype=float)
    if backend == "evenet":
        return build_evenet_feature_batch(frame, config.model.params)
    raise ValueError(f"Unsupported backend '{backend}'.")


def _backend_feature_names(config: ExperimentConfig) -> Any:
    if config.model.backend.lower() == "evenet":
        return resolve_evenet_input_spec(config.model.params).feature_names
    return list(config.dataset.features)


def _env_rank() -> int:
    return int(os.environ.get("RANK", "0"))


def _is_primary_process() -> bool:
    return _env_rank() == 0


def _evenet_cache_enabled(config: ExperimentConfig) -> bool:
    return config.model.backend.lower() == "evenet" and bool(config.model.params.get("cache_tensors", False))


def _import_torch_for_cache() -> Any:
    try:
        import torch
    except ModuleNotFoundError as error:
        raise ModuleNotFoundError(
            "torch is required to use EveNet tensor caching. Install dependencies from requirements.txt."
        ) from error
    return torch


def _evenet_cache_dir(config: ExperimentConfig) -> Path:
    cache_dir = config.model.params.get("cache_dir")
    if cache_dir is None:
        return config.run.output_dir / "cache" / "evenet_inputs"
    cache_path = Path(cache_dir)
    if cache_path.is_absolute():
        return cache_path
    return (config.run.output_dir / cache_path).resolve()


def _evenet_cache_files(config: ExperimentConfig) -> list[dict[str, Any]]:
    files: list[dict[str, Any]] = []
    for file_path in discover_root_files(config.dataset.root_dir, config.dataset.file_pattern):
        metadata = parse_file_metadata(file_path, config.dataset.metadata)
        if metadata is None:
            continue
        stat = file_path.stat()
        files.append(
            {
                "path": str(file_path),
                "size": stat.st_size,
                "mtime_ns": stat.st_mtime_ns,
            }
        )
    if not files:
        raise RuntimeError(
            f"No labelled ROOT files were found under {config.dataset.root_dir}. "
            "Check dataset.root_dir, metadata.filename_patterns, and class mapping rules."
        )
    return files


def _evenet_cache_fingerprint(config: ExperimentConfig) -> str:
    files = _evenet_cache_files(config)
    payload = {
        "cache_version": EVENET_CACHE_VERSION,
        "dataset": {
            "root_dir": str(config.dataset.root_dir),
            "tree_name": config.dataset.tree_name,
            "file_pattern": config.dataset.file_pattern,
            "training_selection": config.dataset.training_selection,
            "evaluation_selections": config.dataset.evaluation_selections,
            "metadata": {
                "skip_unknown_files": config.dataset.metadata.skip_unknown_files,
                "filename_patterns": config.dataset.metadata.filename_patterns,
                "sample_map_by_process": config.dataset.metadata.sample_map_by_process,
                "sample_map_by_dsid": config.dataset.metadata.sample_map_by_dsid,
                "sample_rules": config.dataset.metadata.sample_rules,
                "class_definitions": config.dataset.metadata.class_definitions,
                "active_class_definition": config.dataset.metadata.active_class_definition,
            },
        },
        "split": {
            "train_fraction": config.split.train_fraction,
            "shuffle": config.split.shuffle,
            "stratify": config.split.stratify,
            "random_seed": config.split.random_seed,
        },
        "evenet_input_spec": resolve_evenet_input_spec(config.model.params).to_dict(),
        "files": files,
    }
    digest = hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()
    return digest[:16]


def _resolve_evenet_cache_root(config: ExperimentConfig) -> Path | None:
    if not _evenet_cache_enabled(config):
        return None
    return _evenet_cache_dir(config) / _evenet_cache_fingerprint(config)


def evenet_training_cache_ready(config: ExperimentConfig) -> bool:
    cache_root = _resolve_evenet_cache_root(config)
    if cache_root is None:
        return False
    required_paths = [
        _prepared_cache_path(cache_root),
        cache_root / _cache_file_name("train"),
        cache_root / _cache_file_name("validation"),
    ]
    return all(path.exists() for path in required_paths)


def _cache_file_name(name: str) -> str:
    return name.replace(":", "__").replace("/", "_") + ".pt"


def _prepared_cache_path(cache_root: Path) -> Path:
    return cache_root / EVENET_PREPARED_CACHE_FILE


def _load_cached_evenet_inputs(cache_path: Path) -> dict[str, Any]:
    torch = _import_torch_for_cache()
    LOGGER.info("Loading cached EveNet tensors from %s", cache_path)
    payload = torch.load(cache_path, map_location="cpu", weights_only=False)
    return {
        "x": payload["x"],
        "x_mask": payload["x_mask"],
        "globals": payload["globals"],
    }


def _save_cached_evenet_inputs(cache_path: Path, inputs: dict[str, Any]) -> None:
    torch = _import_torch_for_cache()
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    LOGGER.info("Saving cached EveNet tensors to %s", cache_path)
    torch.save(inputs, cache_path)


def _compact_cached_frame(frame) -> pd.DataFrame:
    columns = [column for column in ("class_id", "class_name", "event_weight", "training_weight") if column in frame.columns]
    compact = frame.loc[:, columns].copy().reset_index(drop=True)
    if "class_id" in compact.columns:
        compact["class_id"] = compact["class_id"].to_numpy(dtype=np.int16, copy=False)
    for column in ("event_weight", "training_weight"):
        if column in compact.columns:
            compact[column] = compact[column].to_numpy(dtype=np.float32, copy=False)
    if "class_name" in compact.columns:
        compact["class_name"] = compact["class_name"].astype("category")
    return compact


def _save_evenet_prepared_cache(
    cache_root: Path,
    *,
    class_names: list[str],
    features: list[str],
    model_feature_names: Any,
    summary: dict[str, Any],
    train_frame,
    validation_frame,
    evaluation_frames: dict[str, Any],
) -> None:
    torch = _import_torch_for_cache()
    cache_root.mkdir(parents=True, exist_ok=True)
    payload = {
        "cache_version": EVENET_CACHE_VERSION,
        "class_names": list(class_names),
        "features": list(features),
        "model_feature_names": model_feature_names,
        "summary": summary,
        "train_frame": _compact_cached_frame(train_frame),
        "validation_frame": _compact_cached_frame(validation_frame),
        "evaluation_frames": {
            name: _compact_cached_frame(frame) for name, frame in evaluation_frames.items()
        },
    }
    cache_path = _prepared_cache_path(cache_root)
    LOGGER.info("Saving prepared EveNet cache metadata to %s", cache_path)
    torch.save(payload, cache_path)


def _load_evenet_prepared_cache(
    *,
    cache_root: Path,
    include_model_inputs: bool,
) -> PreparedData | None:
    cache_path = _prepared_cache_path(cache_root)
    if not cache_path.exists():
        return None

    torch = _import_torch_for_cache()
    LOGGER.info("Loading prepared EveNet cache metadata from %s", cache_path)
    payload = torch.load(cache_path, map_location="cpu", weights_only=False)
    if payload.get("cache_version") != EVENET_CACHE_VERSION:
        LOGGER.info("Ignoring EveNet cache at %s because the cache version changed.", cache_root)
        return None

    required_inputs: list[str] = ["train", "validation"] if include_model_inputs else []
    missing_inputs = [
        name for name in required_inputs
        if not (cache_root / _cache_file_name(name)).exists()
    ]
    if missing_inputs:
        LOGGER.info(
            "EveNet prepared cache at %s is incomplete for this command; missing inputs: %s. Falling back to ROOT reads.",
            cache_root,
            ", ".join(missing_inputs),
        )
        return None

    class_names = list(payload["class_names"])
    label_mapping = build_label_mapping(class_names)
    train_frame = payload["train_frame"]
    validation_frame = payload["validation_frame"]
    evaluation_frames = dict(payload["evaluation_frames"])
    collection = DatasetCollection(
        events=pd.DataFrame(),
        training_frame=train_frame,
        evaluation_frames=evaluation_frames,
        features=list(payload.get("features", [])),
        label_mapping=label_mapping,
        file_summaries=[],
        summary=dict(payload["summary"]),
    )
    split = DatasetSplit(
        train_frame=train_frame,
        validation_frame=validation_frame,
        features=list(payload.get("features", [])),
        class_names=class_names,
    )
    train_inputs = _load_cached_evenet_inputs(cache_root / _cache_file_name("train")) if include_model_inputs else None
    validation_inputs = (
        _load_cached_evenet_inputs(cache_root / _cache_file_name("validation")) if include_model_inputs else None
    )
    LOGGER.info("Using prepared EveNet cache from %s. ROOT files will not be read.", cache_root)
    return PreparedData(
        backend="evenet",
        loaded_from_cache=True,
        collection=collection,
        split=split,
        preprocessor=None,
        model_feature_names=payload["model_feature_names"],
        train_inputs=train_inputs,
        validation_inputs=validation_inputs,
        evenet_cache_root=cache_root,
        evaluation_frames=evaluation_frames,
        summary=dict(payload["summary"]),
    )


def _log_evenet_input_summary(name: str, inputs: dict[str, Any] | None) -> None:
    if not inputs:
        LOGGER.info("Prepared EveNet %s inputs: empty", name)
        return
    x = inputs["x"]
    x_mask = inputs["x_mask"]
    globals_array = inputs["globals"]
    avg_particles = float(x_mask.sum(axis=1).mean()) if len(x_mask) else 0.0
    max_particles = int(x_mask.sum(axis=1).max()) if len(x_mask) else 0
    LOGGER.info(
        "Prepared EveNet %s inputs: x=%s, x_mask=%s, globals=%s, avg_particles=%.2f, max_particles=%d",
        name,
        tuple(x.shape),
        tuple(x_mask.shape),
        tuple(globals_array.shape),
        avg_particles,
        max_particles,
    )


def _prepare_backend_inputs_with_logging(
    config: ExperimentConfig,
    frame,
    *,
    backend: str,
    name: str,
    cache_root: Path | None = None,
) -> Any:
    LOGGER.info("Preparing %s backend inputs for '%s' (%d events).", backend, name, len(frame))
    if backend == "evenet" and cache_root is not None:
        cache_path = cache_root / _cache_file_name(name)
        if cache_path.exists():
            return _load_cached_evenet_inputs(cache_path)
    start_time = time.perf_counter()
    inputs = _prepare_backend_inputs(config, frame, backend=backend)
    elapsed = time.perf_counter() - start_time
    LOGGER.info("Prepared %s backend inputs for '%s' in %.1fs.", backend, name, elapsed)
    if backend == "evenet" and cache_root is not None:
        cache_path = cache_root / _cache_file_name(name)
        _save_cached_evenet_inputs(cache_path, inputs)
    return inputs


def _build_backend_inputs_for_frame(
    config: ExperimentConfig,
    frame,
    *,
    backend: str,
    name: str,
    cache_root: Path | None = None,
) -> Any:
    if frame.empty:
        return None
    inputs = _prepare_backend_inputs_with_logging(
        config,
        frame,
        backend=backend,
        name=name,
        cache_root=cache_root,
    )
    if backend == "evenet":
        _log_evenet_input_summary(name, inputs)
    return inputs


def write_input_dqm(prepared: PreparedData, output_dir: Path, config: ExperimentConfig) -> None:
    """Write backend-specific input DQM plots."""
    backend = config.model.backend.lower()
    plot_dir = output_dir / "plots" / "input_dqm"
    if backend == "evenet":
        if prepared.train_inputs is None or prepared.validation_inputs is None:
            raise ValueError("EveNet input DQM requires prepared train and validation inputs.")
        LOGGER.info("Generating EveNet input DQM plots.")
        plot_evenet_input_dqm(
            prepared.train_inputs,
            prepared.validation_inputs,
            prepared.split.train_frame,
            prepared.split.validation_frame,
            prepared.split.class_names,
            prepared.model_feature_names,
            plot_dir,
            config.plots.input,
            style=config.plots.style,
        )
        return
    if prepared.split.features:
        LOGGER.info("Generating pre-training input DQM plots.")
        plot_input_dqm(
            prepared.split.train_frame,
            prepared.split.validation_frame,
            prepared.split.features,
            prepared.split.class_names,
            plot_dir,
            config.plots.input,
            style=config.plots.style,
        )
        return
    LOGGER.info("No scalar dataset.features configured; skipping input DQM plots.")


def write_dataset_summary(output_dir: Path, summary: dict[str, Any]) -> None:
    """Write dataset summary files under an output directory."""
    _save_json(output_dir / "dataset_summary.json", summary)
    _save_yaml(output_dir / "dataset_summary.yaml", summary)
    _save_text(output_dir / "dataset_summary.txt", dataset_summary_text(summary))


def prepare_training_data(
    config: ExperimentConfig,
    *,
    include_model_inputs: bool = True,
) -> PreparedData:
    """Build dataset, split it, and fit preprocessing."""
    backend = config.model.backend.lower()
    model_feature_names = _backend_feature_names(config)
    evenet_cache_root = _resolve_evenet_cache_root(config)
    if evenet_cache_root is not None:
        cached = _load_evenet_prepared_cache(
            cache_root=evenet_cache_root,
            include_model_inputs=include_model_inputs,
        )
        if cached is not None:
            return cached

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

    preprocessor: FeaturePreprocessor | None
    evaluation_frames: dict[str, Any] = {}
    evaluation_preprocessing_summary: dict[str, Any] = {}
    if backend == "xgboost":
        LOGGER.info("Fitting feature preprocessor on %d features.", len(collection.features))
        preprocessor = fit_feature_preprocessor(train_raw, collection.features, config.preprocessing)
        train_clean, train_preproc_summary = preprocessor.transform(train_raw)
        validation_clean, validation_preproc_summary = preprocessor.transform(validation_raw)
        LOGGER.info(
            "Preprocessing complete. Train removed=%d, validation removed=%d",
            train_preproc_summary["rows_removed"],
            validation_preproc_summary["rows_removed"],
        )
        for name, frame in collection.evaluation_frames.items():
            LOGGER.info("Preprocessing evaluation region '%s' with %d events.", name, len(frame))
            evaluation_frames[name], evaluation_preprocessing_summary[name] = preprocessor.transform(frame)
            LOGGER.info(
                "Evaluation region '%s' ready: %d events after preprocessing.",
                name,
                len(evaluation_frames[name]),
            )
    else:
        LOGGER.info("Skipping scalar preprocessing for EveNet; inputs are built from vector ntuple branches.")
        preprocessor = None
        train_clean = train_raw
        validation_clean = validation_raw
        train_preproc_summary = _identity_preprocessing_summary(train_clean)
        validation_preproc_summary = _identity_preprocessing_summary(validation_clean)
        evaluation_frames = dict(collection.evaluation_frames)
        evaluation_preprocessing_summary = {
            name: _identity_preprocessing_summary(frame) for name, frame in evaluation_frames.items()
        }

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
    if evenet_cache_root is not None:
        LOGGER.info("EveNet tensor cache enabled: %s", evenet_cache_root)

    train_inputs = None
    validation_inputs = None
    if include_model_inputs:
        train_inputs = _build_backend_inputs_for_frame(
            config,
            train_clean,
            backend=backend,
            name="train",
            cache_root=evenet_cache_root,
        )
        validation_inputs = _build_backend_inputs_for_frame(
            config,
            validation_clean,
            backend=backend,
            name="validation",
            cache_root=evenet_cache_root,
        )
        if backend == "evenet" and evenet_cache_root is not None:
            for region_name in evaluation_frames:
                if not _evaluation_region_matches_training_selection(config, region_name):
                    continue
                region_cache_path = evenet_cache_root / _cache_file_name(f"evaluation:{region_name}")
                if region_cache_path.exists():
                    continue
                LOGGER.info(
                    "Synthesizing EveNet cache for evaluation region '%s' from train/validation splits.",
                    region_name,
                )
                _save_cached_evenet_inputs(
                    region_cache_path,
                    _concatenate_evenet_inputs(train_inputs, validation_inputs),
                )
    else:
        LOGGER.info("Skipping %s model input preparation for this command.", backend)

    summary = dict(collection.summary)
    summary["preprocessing"] = {
        "strategy": preprocessor.to_dict() if preprocessor is not None else None,
        "train": train_preproc_summary,
        "validation": validation_preproc_summary,
        "evaluation_regions": evaluation_preprocessing_summary,
    }
    if backend == "evenet":
        summary["evenet_input_spec"] = resolve_evenet_input_spec(config.model.params).to_dict()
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
    if evenet_cache_root is not None:
        _save_evenet_prepared_cache(
            evenet_cache_root,
            class_names=class_names,
            features=collection.features,
            model_feature_names=model_feature_names,
            summary=summary,
            train_frame=train_clean,
            validation_frame=validation_clean,
            evaluation_frames=evaluation_frames,
        )
    LOGGER.info("Prepared data summary ready.")
    return PreparedData(
        backend=backend,
        loaded_from_cache=False,
        collection=collection,
        split=split,
        preprocessor=preprocessor,
        model_feature_names=model_feature_names,
        train_inputs=train_inputs,
        validation_inputs=validation_inputs,
        evenet_cache_root=evenet_cache_root,
        evaluation_frames=evaluation_frames,
        summary=summary,
    )


def _resolve_split_inputs(prepared: PreparedData, config: ExperimentConfig) -> tuple[Any, Any]:
    train_inputs = prepared.train_inputs
    validation_inputs = prepared.validation_inputs
    if train_inputs is None:
        train_inputs = _build_backend_inputs_for_frame(
            config,
            prepared.split.train_frame,
            backend=prepared.backend,
            name="train",
            cache_root=prepared.evenet_cache_root,
        )
    if validation_inputs is None:
        validation_inputs = _build_backend_inputs_for_frame(
            config,
            prepared.split.validation_frame,
            backend=prepared.backend,
            name="validation",
            cache_root=prepared.evenet_cache_root,
        )
    return train_inputs, validation_inputs


def _evaluation_region_matches_training_selection(config: ExperimentConfig, region_name: str) -> bool:
    region_selection = config.dataset.evaluation_selections.get(region_name)
    training_selection = config.dataset.training_selection
    if not region_selection or not training_selection:
        return False
    return normalize_selection(region_selection).strip() == normalize_selection(training_selection).strip()


def _concatenate_evenet_inputs(first: dict[str, np.ndarray], second: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    return {
        "x": np.concatenate([np.asarray(first["x"]), np.asarray(second["x"])], axis=0),
        "x_mask": np.concatenate([np.asarray(first["x_mask"]), np.asarray(second["x_mask"])], axis=0),
        "globals": np.concatenate([np.asarray(first["globals"]), np.asarray(second["globals"])], axis=0),
    }


def _resolve_evaluation_region_frame_and_inputs(
    prepared: PreparedData,
    config: ExperimentConfig,
    region_name: str,
    frame,
    train_inputs: Any,
    validation_inputs: Any,
) -> tuple[Any, Any]:
    cache_root = prepared.evenet_cache_root
    cache_path = cache_root / _cache_file_name(f"evaluation:{region_name}") if cache_root is not None else None
    if cache_path is not None and cache_path.exists():
        region_inputs = _load_cached_evenet_inputs(cache_path)
        _log_evenet_input_summary(f"evaluation:{region_name}", region_inputs)
        return frame, region_inputs

    if prepared.backend == "evenet" and _evaluation_region_matches_training_selection(config, region_name):
        if train_inputs is None or validation_inputs is None:
            raise ValueError(
                f"Cannot compose EveNet evaluation region '{region_name}' because train/validation inputs are unavailable."
            )
        region_frame = pd.concat([prepared.split.train_frame, prepared.split.validation_frame], ignore_index=True)
        region_inputs = _concatenate_evenet_inputs(train_inputs, validation_inputs)
        LOGGER.info(
            "Composed EveNet evaluation inputs for '%s' from cached train/validation splits because the selection "
            "matches the training region.",
            region_name,
        )
        if cache_path is not None:
            _save_cached_evenet_inputs(cache_path, region_inputs)
        _log_evenet_input_summary(f"evaluation:{region_name}", region_inputs)
        return region_frame, region_inputs

    if prepared.backend == "evenet":
        missing_branches = [branch for branch in required_evenet_branches(config.model.params) if branch not in frame.columns]
        if missing_branches:
            raise ValueError(
                "Evaluation region "
                f"'{region_name}' is not cached and cannot be rebuilt from compact cached metadata because the "
                f"required raw vector branches are unavailable. Missing branches: {missing_branches}. "
                "Run one uncached training/evaluation pass for this region or make the evaluation selection match "
                "the training selection so it can be reconstructed from cached train/validation inputs."
            )

    region_inputs = _build_backend_inputs_for_frame(
        config,
        frame,
        backend=prepared.backend,
        name=f"evaluation:{region_name}",
        cache_root=cache_root,
    )
    return frame, region_inputs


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
    use_distributed_prediction = prepared.backend == "evenet" and int(os.environ.get("WORLD_SIZE", "1")) > 1
    is_primary = _is_primary_process()
    dist = None
    if use_distributed_prediction:
        try:
            import torch.distributed as dist  # type: ignore
        except ModuleNotFoundError:
            dist = None

    def prediction_barrier() -> None:
        if dist is not None and dist.is_available() and dist.is_initialized():
            dist.barrier()

    class_names = prepared.split.class_names
    train_inputs, validation_inputs = _resolve_split_inputs(prepared, config)
    LOGGER.info("Predicting scores for training split (%d events).", len(prepared.split.train_frame))
    train_scores = model.predict_proba(train_inputs)
    LOGGER.info("Predicting scores for validation split (%d events).", len(prepared.split.validation_frame))
    validation_scores = model.predict_proba(validation_inputs)

    average_modes = tuple(config.evaluation.roc_average_modes)
    metrics_payload: dict[str, Any] = {}
    if is_primary:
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

        metrics_payload = {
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
    prediction_barrier()

    for region_name, frame in prepared.evaluation_frames.items():
        if frame.empty:
            LOGGER.info("Evaluation region '%s' is empty after preprocessing. Skipping score prediction.", region_name)
            if is_primary:
                metrics_payload["evaluation_regions"][region_name] = {
                    "summary": compute_basic_frame_summary(frame, class_names),
                    "roc": None,
                    "confusion_matrix": None,
                }
        else:
            LOGGER.info("Predicting scores for evaluation region '%s' (%d events).", region_name, len(frame))
            region_frame, region_inputs = _resolve_evaluation_region_frame_and_inputs(
                prepared,
                config,
                region_name,
                frame,
                train_inputs,
                validation_inputs,
            )
            scores = model.predict_proba(region_inputs)
            if is_primary:
                (
                    scored_frame,
                    region_summary,
                    region_roc_metrics,
                    region_roc_curves,
                    region_confusion,
                ) = _evaluate_scored_frame(
                    region_frame,
                    region_frame["class_id"].to_numpy(dtype=int),
                    class_names,
                    region_frame["event_weight"].to_numpy(dtype=float),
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
        prediction_barrier()

    if use_distributed_prediction and dist is not None and dist.is_available() and dist.is_initialized():
        try:
            dist.barrier()
        finally:
            dist.destroy_process_group()

    if not is_primary:
        LOGGER.info("Distributed EveNet prediction complete on rank %d.", _env_rank())
        return {}

    LOGGER.info("Writing evaluation metrics to %s", output_dir / "metrics")
    _save_json(output_dir / "metrics" / "metrics.json", metrics_payload)
    _save_yaml(output_dir / "metrics" / "metrics.yaml", metrics_payload)
    LOGGER.info("Evaluation complete.")
    return metrics_payload


def train_from_config(config: ExperimentConfig) -> dict[str, Any]:
    """End-to-end training entry point."""
    LOGGER.info("Starting train command.")
    prepared = prepare_training_data(config, include_model_inputs=True)
    backend = config.model.backend.lower()
    is_primary = _is_primary_process()
    output_dir = config.run.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    config_dict = config.to_dict()

    if is_primary:
        LOGGER.info("Writing config snapshot and dataset summary to %s", output_dir)
        _save_json(output_dir / "config_snapshot.json", config_dict)
        _save_yaml(output_dir / "config_snapshot.yaml", config_dict)
        write_dataset_summary(output_dir / "dataset", prepared.summary)
        if prepared.backend == "evenet" and prepared.loaded_from_cache:
            LOGGER.info("Skipping EveNet input DQM because prepared inputs were loaded from cache.")
        else:
            write_input_dqm(prepared, output_dir, config)
    else:
        LOGGER.info("Skipping config, summary, and input DQM writes on rank %d.", _env_rank())

    LOGGER.info("Creating model backend '%s'.", config.model.backend)
    model = create_model(
        config.model,
        prepared.model_feature_names,
        prepared.split.class_names,
        model_dir=output_dir / "model",
    )
    LOGGER.info("Beginning model fit.")
    if prepared.train_inputs is None or prepared.validation_inputs is None:
        raise ValueError("Training requires prepared train and validation inputs.")
    fit_metadata = model.fit(
        prepared.train_inputs,
        prepared.split.y_train,
        sample_weight=prepared.split.w_train,
        X_validation=prepared.validation_inputs,
        y_validation=prepared.split.y_validation,
        validation_sample_weight=prepared.split.w_validation,
    )
    use_distributed_prediction = backend == "evenet" and int(os.environ.get("WORLD_SIZE", "1")) > 1
    evaluation_metrics = None
    if is_primary:
        LOGGER.info("Saving trained model artifact.")
        model.save(
            output_dir / "model",
            extra_metadata={
                "fit_metadata": fit_metadata,
                "preprocessor": prepared.preprocessor.to_dict() if prepared.preprocessor is not None else None,
                "label_mapping": prepared.collection.label_mapping.class_to_id,
                "training_weights": prepared.summary.get("training_weights", {}),
                "class_balance": prepared.summary.get("class_balance", {}),
                "model_input_backend": backend,
            },
        )
    if use_distributed_prediction:
        if is_primary:
            LOGGER.info("Beginning post-training evaluation with distributed EveNet prediction.")
        else:
            LOGGER.info("Participating in distributed EveNet prediction on rank %d.", _env_rank())
        evaluation_metrics = evaluate_with_model(model, prepared, output_dir, config)
        if is_primary:
            LOGGER.info("Training complete. Outputs written to %s", output_dir)
    elif is_primary:
        LOGGER.info("Beginning post-training evaluation.")
        evaluation_metrics = evaluate_with_model(model, prepared, output_dir, config)
        LOGGER.info("Training complete. Outputs written to %s", output_dir)
    else:
        LOGGER.info("Skipping model save and post-training evaluation on rank %d.", _env_rank())
    return {
        "output_dir": str(output_dir),
        "fit_metadata": fit_metadata,
        "metrics": evaluation_metrics,
    }
