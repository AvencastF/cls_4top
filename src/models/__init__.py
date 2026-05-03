"""Model registry and helpers."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from src.config import ModelConfig
from src.models.base import BaseClassifierModel
from src.models.evenet_model import EvenetClassifierModel
from src.models.xgboost_model import XGBoostClassifierModel


def create_model(
    config: ModelConfig,
    feature_names: Any,
    class_names: list[str],
    model_dir: Path | None = None,
) -> BaseClassifierModel:
    """Instantiate the configured model backend."""
    backend = config.backend.lower()
    if backend == "xgboost":
        return XGBoostClassifierModel(
            feature_names=feature_names,
            class_names=class_names,
            params=config.params,
            artifact_name=config.artifact_name,
            early_stopping_rounds=config.early_stopping_rounds,
            fit_verbose=config.fit_verbose,
        )
    if backend == "evenet":
        return EvenetClassifierModel(
            feature_names=feature_names,
            class_names=class_names,
            params=config.params,
            artifact_name=config.artifact_name,
            model_dir=model_dir,
        )
    raise ValueError(f"Unsupported model backend '{config.backend}'.")


def load_model(model_dir: Path) -> BaseClassifierModel:
    """Load a saved model artifact."""
    metadata_path = model_dir / "metadata.json"
    if not metadata_path.exists():
        raise FileNotFoundError(f"Model metadata not found: {metadata_path}")
    import json

    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    backend = metadata["backend"].lower()
    if backend == "xgboost":
        return XGBoostClassifierModel.load(model_dir)
    if backend == "evenet":
        return EvenetClassifierModel.load(model_dir)
    raise ValueError(f"Unsupported saved model backend '{backend}'.")


__all__ = ["BaseClassifierModel", "EvenetClassifierModel", "XGBoostClassifierModel", "create_model", "load_model"]
