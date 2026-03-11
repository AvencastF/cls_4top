from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
from typing import Any

import numpy as np

from src.logging_utils import get_logger
from src.models.base import BaseClassifierModel

LOGGER = get_logger(__name__)


def _import_xgboost() -> Any:
    try:
        import xgboost as xgb
    except ModuleNotFoundError as error:
        raise ModuleNotFoundError(
            "xgboost is required for training and evaluation. Install dependencies from requirements.txt."
        ) from error
    return xgb


def _sanitize_sample_weight(
    X: np.ndarray,
    y: np.ndarray,
    sample_weight: np.ndarray | None,
    dataset_name: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None, dict[str, int]]:
    """Prepare weights for XGBoost, which requires strictly positive values."""
    metadata = {
        "rows_before": int(len(y)),
        "rows_after": int(len(y)),
        "rows_removed_nonpositive": 0,
        "rows_removed_nonfinite": 0,
    }
    if sample_weight is None:
        return X, y, None, metadata

    weights = np.asarray(sample_weight, dtype=float)
    finite_mask = np.isfinite(weights)
    metadata["rows_removed_nonfinite"] = int((~finite_mask).sum())
    if np.any(weights[finite_mask] < 0.0):
        negative_count = int((weights[finite_mask] < 0.0).sum())
        raise ValueError(
            f"XGBoost does not support negative {dataset_name} sample weights "
            f"({negative_count} rows). Use weights.mode: zero_negative or weights.mode: abs."
        )

    positive_mask = finite_mask & (weights > 0.0)
    metadata["rows_removed_nonpositive"] = int((finite_mask & (weights <= 0.0)).sum())
    if not np.any(positive_mask):
        raise ValueError(
            f"No positive {dataset_name} sample weights remain for XGBoost training."
        )

    metadata["rows_after"] = int(positive_mask.sum())
    return X[positive_mask], y[positive_mask], weights[positive_mask], metadata


@dataclass
class XGBoostClassifierModel(BaseClassifierModel):
    """Thin wrapper over xgboost.XGBClassifier."""

    feature_names: list[str]
    class_names: list[str]
    params: dict[str, Any]
    artifact_name: str = "model.json"
    early_stopping_rounds: int | None = None
    fit_verbose: bool | int = 10
    estimator: Any | None = field(default=None, repr=False)

    backend: str = "xgboost"

    def _resolved_params(self) -> dict[str, Any]:
        resolved = dict(self.params)
        resolved.setdefault("objective", "multi:softprob")
        resolved.setdefault("num_class", len(self.class_names))
        resolved.setdefault("eval_metric", "mlogloss")
        resolved.setdefault("random_state", 42)
        if self.early_stopping_rounds is not None:
            resolved.setdefault("early_stopping_rounds", self.early_stopping_rounds)
        return resolved

    def _ensure_estimator(self) -> Any:
        if self.estimator is None:
            xgb = _import_xgboost()
            self.estimator = xgb.XGBClassifier(**self._resolved_params())
        return self.estimator

    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        sample_weight: np.ndarray | None = None,
        X_validation: np.ndarray | None = None,
        y_validation: np.ndarray | None = None,
        validation_sample_weight: np.ndarray | None = None,
    ) -> dict[str, Any]:
        estimator = self._ensure_estimator()
        X_train_fit, y_train_fit, sample_weight_fit, train_weight_metadata = _sanitize_sample_weight(
            X_train,
            y_train,
            sample_weight,
            "training",
        )
        LOGGER.info(
            "Starting XGBoost fit with %d training rows, %d features, %d classes.",
            len(y_train_fit),
            X_train_fit.shape[1],
            len(self.class_names),
        )
        if train_weight_metadata["rows_removed_nonpositive"] or train_weight_metadata["rows_removed_nonfinite"]:
            LOGGER.info(
                "Filtered training weights for XGBoost: removed %d non-positive and %d non-finite rows.",
                train_weight_metadata["rows_removed_nonpositive"],
                train_weight_metadata["rows_removed_nonfinite"],
            )
        fit_kwargs: dict[str, Any] = {}
        validation_weight_metadata: dict[str, int] | None = None
        if X_validation is not None and y_validation is not None:
            X_validation_fit = X_validation
            y_validation_fit = y_validation
            validation_weight_fit = validation_sample_weight
            if validation_sample_weight is not None:
                (
                    X_validation_fit,
                    y_validation_fit,
                    validation_weight_fit,
                    validation_weight_metadata,
                ) = _sanitize_sample_weight(
                    X_validation,
                    y_validation,
                    validation_sample_weight,
                    "validation",
                )
            LOGGER.info("Using %d validation rows for XGBoost early stopping/evaluation.", len(y_validation_fit))
            if validation_weight_metadata and (
                validation_weight_metadata["rows_removed_nonpositive"]
                or validation_weight_metadata["rows_removed_nonfinite"]
            ):
                LOGGER.info(
                    "Filtered validation weights for XGBoost: removed %d non-positive and %d non-finite rows.",
                    validation_weight_metadata["rows_removed_nonpositive"],
                    validation_weight_metadata["rows_removed_nonfinite"],
                )
            fit_kwargs["eval_set"] = [(X_validation_fit, y_validation_fit)]
            if validation_weight_fit is not None:
                fit_kwargs["sample_weight_eval_set"] = [validation_weight_fit]
            fit_kwargs["verbose"] = self.fit_verbose
        estimator.fit(X_train_fit, y_train_fit, sample_weight=sample_weight_fit, **fit_kwargs)
        evals_result = estimator.evals_result() if hasattr(estimator, "evals_result") else {}
        best_iteration = getattr(estimator, "best_iteration", None)
        best_score = getattr(estimator, "best_score", None)
        LOGGER.info(
            "Finished XGBoost fit. Best iteration: %s, best score: %s",
            best_iteration if best_iteration is not None else "n/a",
            f"{float(best_score):.6f}" if best_score is not None else "n/a",
        )
        return {
            "evals_result": evals_result,
            "best_iteration": int(best_iteration) if best_iteration is not None else None,
            "best_score": float(best_score) if best_score is not None else None,
            "weight_filtering": {
                "train": train_weight_metadata,
                "validation": validation_weight_metadata,
            },
        }

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self._ensure_estimator().predict(X)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return self._ensure_estimator().predict_proba(X)

    def save(self, model_dir: Path, extra_metadata: dict[str, Any] | None = None) -> None:
        estimator = self._ensure_estimator()
        model_dir.mkdir(parents=True, exist_ok=True)
        model_path = model_dir / self.artifact_name
        estimator.save_model(model_path)
        metadata = {
            "backend": self.backend,
            "artifact_name": self.artifact_name,
            "feature_names": self.feature_names,
            "class_names": self.class_names,
            "params": self.params,
            "early_stopping_rounds": self.early_stopping_rounds,
            "fit_verbose": self.fit_verbose,
        }
        if extra_metadata:
            metadata.update(extra_metadata)
        (model_dir / "metadata.json").write_text(json.dumps(metadata, indent=2, sort_keys=True), encoding="utf-8")

    @classmethod
    def load(cls, model_dir: Path) -> "XGBoostClassifierModel":
        metadata = json.loads((model_dir / "metadata.json").read_text(encoding="utf-8"))
        model = cls(
            feature_names=list(metadata["feature_names"]),
            class_names=list(metadata["class_names"]),
            params=dict(metadata.get("params", {})),
            artifact_name=str(metadata.get("artifact_name", "model.json")),
            early_stopping_rounds=metadata.get("early_stopping_rounds"),
            fit_verbose=metadata.get("fit_verbose", 10),
        )
        estimator = model._ensure_estimator()
        estimator.load_model(model_dir / model.artifact_name)
        model.estimator = estimator
        return model
