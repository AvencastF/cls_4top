from __future__ import annotations

from dataclasses import dataclass, field
import importlib
import inspect
import json
from pathlib import Path
import time
from typing import Any

import numpy as np

from src.data.evenet_features import (
    DEFAULT_EVENET_NORMALIZATION_PATH,
    resolve_evenet_input_spec,
)
from src.logging_utils import get_logger
from src.models.base import BaseClassifierModel

LOGGER = get_logger(__name__)


def _import_torch() -> Any:
    try:
        import torch
    except ModuleNotFoundError as error:
        raise ModuleNotFoundError(
            "torch is required for the EveNet backend. Install dependencies from requirements.txt."
        ) from error
    return torch


def _import_evenet_symbol(symbol_name: str) -> Any:
    module_candidates = [
        "evenet_lite",
        "evenet_lite.api",
        "evenet_lite.training",
        "evenet_lite.classifier",
        "evenet",
        "evenet.api",
        "evenet.training",
        "evenet.classifier",
    ]
    for module_name in module_candidates:
        try:
            module = importlib.import_module(module_name)
        except ModuleNotFoundError:
            continue
        if hasattr(module, symbol_name):
            return getattr(module, symbol_name)
    raise ModuleNotFoundError(
        f"Unable to resolve EveNet symbol '{symbol_name}'. Ensure evenet-lite is installed in the active environment."
    )


def _call_with_supported_kwargs(func: Any, **kwargs: Any) -> Any:
    signature = inspect.signature(func)
    if any(parameter.kind == inspect.Parameter.VAR_KEYWORD for parameter in signature.parameters.values()):
        return func(**kwargs)
    supported = {name: value for name, value in kwargs.items() if name in signature.parameters}
    dropped = sorted(set(kwargs) - set(supported))
    if dropped:
        LOGGER.debug("Dropping unsupported EveNet kwargs for %s: %s", getattr(func, "__name__", func), dropped)
    return func(**supported)


def _softmax(values: np.ndarray) -> np.ndarray:
    shifted = values - values.max(axis=1, keepdims=True)
    exp_values = np.exp(shifted)
    return exp_values / exp_values.sum(axis=1, keepdims=True)


def _to_writable_numpy(value: Any, dtype: Any) -> np.ndarray:
    return np.array(value, dtype=dtype, copy=True, order="C")


def _checkpoint_patterns(params: dict[str, Any]) -> list[str]:
    configured = str(params.get("checkpoint_filename_pattern", "*.ckpt"))
    ordered: list[str] = []
    for pattern in (configured, "*.pt", "*.ckpt"):
        if pattern not in ordered:
            ordered.append(pattern)
    return ordered


def _checkpoint_candidates(checkpoint_dir: Path, patterns: list[str]) -> list[Path]:
    if not checkpoint_dir.exists():
        return []
    candidates: list[Path] = []
    seen: set[Path] = set()
    for pattern in patterns:
        for candidate in sorted(checkpoint_dir.glob(pattern), key=lambda path: path.stat().st_mtime):
            resolved = candidate.resolve()
            if resolved in seen:
                continue
            candidates.append(candidate)
            seen.add(resolved)
    return candidates


def _latest_checkpoint(checkpoint_dir: Path, patterns: list[str]) -> Path | None:
    candidates = _checkpoint_candidates(checkpoint_dir, patterns)
    return max(candidates, key=lambda path: path.stat().st_mtime) if candidates else None


def _checkpoint_metric(path: Path) -> float | None:
    torch = _import_torch()
    try:
        payload = torch.load(path, map_location="cpu", weights_only=False)
    except Exception:
        return None
    if not isinstance(payload, dict):
        return None
    extra = payload.get("extra")
    if not isinstance(extra, dict) or extra.get("monitored_metric") is None:
        return None
    try:
        return float(extra["monitored_metric"])
    except (TypeError, ValueError):
        return None


def _best_checkpoint(
    checkpoint_dir: Path,
    patterns: list[str],
    *,
    minimize_metric: bool,
    monitor_metric: str,
) -> Path | None:
    candidates = _checkpoint_candidates(checkpoint_dir, patterns)
    if not candidates:
        return None
    measured = [(metric, path) for path in candidates if (metric := _checkpoint_metric(path)) is not None]
    if not measured:
        return _latest_checkpoint(checkpoint_dir, patterns)
    metric_value, checkpoint_path = (
        min(measured, key=lambda item: item[0])
        if minimize_metric
        else max(measured, key=lambda item: item[0])
    )
    LOGGER.info(
        "Selected EveNet checkpoint %s using %s=%.6f.",
        checkpoint_path,
        monitor_metric,
        metric_value,
    )
    return checkpoint_path


def _normalization_rules() -> dict[str, dict[str, str]]:
    return {
        "x": {
            "energy": "log_normalize",
            "pt": "log_normalize",
            "eta": "normalize",
            "phi": "normalize_uniform",
        },
        "globals": {
            "met": "log_normalize",
            "met_phi": "normalize",
            "HT": "log_normalize",
            "HT_lep": "log_normalize",
            "M_all": "log_normalize",
            "M_leps": "log_normalize",
            "M_bjets": "log_normalize",
        },
    }


def _feature_global_input_dim(feature_names: dict[str, list[str]], *, fallback: int = 0) -> int:
    return len(feature_names.get("globals", [])) + len(feature_names.get("params", [])) or fallback


def _batch_global_input_dim(features: dict[str, Any]) -> int:
    global_dim = int(features["globals"].shape[1])
    if "params" in features:
        global_dim += int(features["params"].shape[1])
    return global_dim


@dataclass
class EvenetClassifierModel(BaseClassifierModel):
    """Optional evenet-lite wrapper."""

    feature_names: dict[str, list[str]]
    class_names: list[str]
    params: dict[str, Any]
    artifact_name: str = "model.ckpt"
    model_dir: Path | None = None
    estimator: Any | None = field(default=None, repr=False)
    best_checkpoint: Path | None = None
    global_input_dim: int | None = None

    backend: str = "evenet"

    @property
    def checkpoint_dir(self) -> Path:
        base_dir = self.model_dir or Path.cwd() / "outputs" / "evenet_model"
        return base_dir / "checkpoints"

    def _to_tensor_batch(self, features: dict[str, Any]) -> dict[str, Any]:
        torch = _import_torch()
        batch: dict[str, Any] = {}
        for name, value in features.items():
            if isinstance(value, torch.Tensor):
                batch[name] = value
                continue
            if name == "x_mask":
                batch[name] = torch.from_numpy(_to_writable_numpy(value, np.bool_))
            else:
                batch[name] = torch.from_numpy(_to_writable_numpy(value, np.float32))
        return batch

    def _load_normalization_stats(self) -> dict[str, Any]:
        torch = _import_torch()
        normalization_path = Path(self.params.get("normalization_path", DEFAULT_EVENET_NORMALIZATION_PATH))
        if not normalization_path.exists():
            raise FileNotFoundError(f"EveNet normalization file not found: {normalization_path}")
        LOGGER.info("Loading EveNet normalization stats from %s", normalization_path)
        normalize_dict = torch.load(normalization_path, map_location="cpu", weights_only=False)
        return {
            "x": {
                "mean": normalize_dict["input_mean"]["Source"],
                "std": normalize_dict["input_std"]["Source"],
            },
            "globals": {
                "mean": normalize_dict["input_mean"]["Conditions"],
                "std": normalize_dict["input_std"]["Conditions"],
            },
        }

    def _resolved_training_kwargs(
        self,
        train_features: dict[str, Any],
        train_labels: Any,
        train_weights: Any,
        val_features: dict[str, Any] | None,
        val_labels: Any | None,
        val_weights: Any | None,
    ) -> dict[str, Any]:
        torch = _import_torch()
        normalization_stats = self._load_normalization_stats()
        global_input_dim = _batch_global_input_dim(train_features)
        self.global_input_dim = global_input_dim
        learning_rate = self.params.get("lr", self.params.get("learning_rate", 1e-3))
        checkpoint_dir = self.checkpoint_dir
        checkpoint_dir.mkdir(parents=True, exist_ok=True)

        resume_from = self.params.get("resume_from")
        if self.params.get("continue_training") and resume_from is None:
            latest = _latest_checkpoint(checkpoint_dir, _checkpoint_patterns(self.params))
            if latest is not None:
                resume_from = latest
        LOGGER.info(
            "Configuring EveNet fit: epochs=%d, batch_size=%d, lr=%s, checkpoint_dir=%s, resume_from=%s",
            int(self.params.get("epochs", 25)),
            int(self.params.get("batch_size", 512)),
            learning_rate,
            checkpoint_dir,
            resume_from,
        )

        kwargs = {
            "train_features": train_features,
            "train_labels": torch.from_numpy(_to_writable_numpy(train_labels, np.int64)),
            "train_weights": torch.from_numpy(_to_writable_numpy(np.abs(np.asarray(train_weights, dtype=np.float32)), np.float32)),
            "val_features": val_features,
            "val_labels": torch.from_numpy(_to_writable_numpy(val_labels, np.int64)) if val_labels is not None else None,
            "val_weights": (
                torch.from_numpy(_to_writable_numpy(val_weights, np.float32))
                if val_weights is not None
                else None
            ),
            "class_labels": list(self.class_names),
            "global_input_dim": global_input_dim,
            "feature_names": self.feature_names,
            "epochs": int(self.params.get("epochs", 25)),
            "batch_size": int(self.params.get("batch_size", 512)),
            "sampler": self.params.get("sampler"),
            "checkpoint_path": str(checkpoint_dir),
            "resume_from": str(resume_from) if resume_from is not None else None,
            "save_top_k": int(self.params.get("save_top_k", 1)),
            "monitor_metric": self.params.get("monitor_metric", "val_loss"),
            "normalization_rules": self.params.get("normalization_rules", _normalization_rules()),
            "normalization_stats": normalization_stats,
            "pretrained": bool(self.params.get("pretrained", False)),
            "pretrained_path": self.params.get("pretrained_path"),
            "pretrained_source": self.params.get("pretrained_source", "local"),
            "module_lists": self.params.get("module_lists"),
            "lr": learning_rate,
            "weight_decay": self.params.get("weight_decay"),
            "early_stop_patience": self.params.get("early_stop_patience", self.params.get("early_stop", 10)),
            "n_ensemble": int(self.params.get("n_ensemble", self.params.get("ensemble", 1))),
            "loss_gamma": self.params.get("loss_gamma", self.params.get("gamma")),
            "use_adapter": bool(self.params.get("use_adapter", False)),
            "use_peft": bool(self.params.get("use_peft", self.params.get("use_adapter", False))),
            "callbacks": self.params.get("callbacks", []),
            "use_wandb": bool(self.params.get("use_wandb", False)),
            "wandb": self.params.get("wandb"),
        }
        return kwargs

    def _load_classifier_from_checkpoint(self) -> Any:
        if self.best_checkpoint is None:
            selected = _best_checkpoint(
                self.checkpoint_dir,
                _checkpoint_patterns(self.params),
                minimize_metric=bool(self.params.get("minimize_metric", True)),
                monitor_metric=str(self.params.get("monitor_metric", "val_loss")),
            )
            if selected is None:
                raise FileNotFoundError(f"No EveNet checkpoints found in {self.checkpoint_dir}")
            self.best_checkpoint = selected

        classifier_cls = _import_evenet_symbol("EvenetLiteClassifier")
        init_kwargs = {
            "class_labels": list(self.class_names),
            "global_input_dim": self.global_input_dim or _feature_global_input_dim(self.feature_names, fallback=10),
            "n_ensemble": int(self.params.get("n_ensemble", self.params.get("ensemble", 1))),
            "use_adapter": bool(self.params.get("use_adapter", False)),
        }
        classifier = _call_with_supported_kwargs(classifier_cls, **init_kwargs)
        load_checkpoint = getattr(classifier, "load_checkpoint", None)
        if load_checkpoint is None:
            raise AttributeError("EvenetLiteClassifier.load_checkpoint is not available in the active evenet-lite package.")
        _call_with_supported_kwargs(load_checkpoint, path=self.best_checkpoint, checkpoint_path=self.best_checkpoint, feature_names=self.feature_names)
        return classifier

    def fit(
        self,
        X_train: dict[str, Any],
        y_train: np.ndarray,
        sample_weight: np.ndarray | None = None,
        X_validation: dict[str, Any] | None = None,
        y_validation: np.ndarray | None = None,
        validation_sample_weight: np.ndarray | None = None,
    ) -> dict[str, Any]:
        if sample_weight is None:
            sample_weight = np.ones(len(y_train), dtype=np.float32)
        if X_validation is None or y_validation is None:
            raise ValueError("EveNet training requires a validation split.")

        run_evenet_lite_training = _import_evenet_symbol("run_evenet_lite_training")
        train_features = self._to_tensor_batch(X_train)
        validation_features = self._to_tensor_batch(X_validation)
        LOGGER.info(
            "Starting EveNet fit with train_x=%s, train_globals=%s, val_x=%s, val_globals=%s",
            tuple(train_features["x"].shape),
            tuple(train_features["globals"].shape),
            tuple(validation_features["x"].shape),
            tuple(validation_features["globals"].shape),
        )
        training_kwargs = self._resolved_training_kwargs(
            train_features,
            y_train,
            sample_weight,
            validation_features,
            y_validation,
            validation_sample_weight,
        )

        start_time = time.time()
        self.estimator = _call_with_supported_kwargs(run_evenet_lite_training, **training_kwargs)
        elapsed = time.time() - start_time

        self.best_checkpoint = _best_checkpoint(
            self.checkpoint_dir,
            _checkpoint_patterns(self.params),
            minimize_metric=bool(self.params.get("minimize_metric", True)),
            monitor_metric=str(self.params.get("monitor_metric", "val_loss")),
        )
        if self.best_checkpoint is None:
            raise FileNotFoundError(f"EveNet training finished without producing a checkpoint in {self.checkpoint_dir}")
        # Drop the fitted trainer to avoid keeping the full training datasets resident in memory.
        self.estimator = None
        LOGGER.info("Finished EveNet fit in %.2f seconds. Best checkpoint: %s", elapsed, self.best_checkpoint)
        return {
            "fit_time_seconds": float(elapsed),
            "checkpoint_dir": str(self.checkpoint_dir),
            "best_checkpoint": str(self.best_checkpoint),
            "global_input_dim": self.global_input_dim,
            "normalization_path": str(self.params.get("normalization_path", DEFAULT_EVENET_NORMALIZATION_PATH)),
        }

    def predict_proba(self, X: dict[str, Any]) -> np.ndarray:
        torch = _import_torch()
        if self.estimator is None:
            self.estimator = self._load_classifier_from_checkpoint()
        features = self._to_tensor_batch(X)
        batch_size = int(self.params.get("predict_batch_size", self.params.get("batch_size", 512) * 8))
        LOGGER.info(
            "Running EveNet prediction: x=%s, globals=%s, batch_size=%d",
            tuple(features["x"].shape),
            tuple(features["globals"].shape),
            batch_size,
        )
        predict_fn = getattr(self.estimator, "predict", None)
        if predict_fn is None:
            raise AttributeError("Loaded EveNet classifier does not expose a predict method.")
        prediction = _call_with_supported_kwargs(
            predict_fn,
            features=features,
            eval_features=features,
            batch_size=batch_size,
        )
        if isinstance(prediction, torch.Tensor):
            prediction_array = prediction.detach().cpu().numpy()
        else:
            prediction_array = np.asarray(prediction)
        if prediction_array.ndim != 2:
            raise ValueError(f"EveNet predict output must be 2D, got shape {prediction_array.shape}")
        row_sums = prediction_array.sum(axis=1)
        if np.all(prediction_array >= 0.0) and np.allclose(row_sums, 1.0, atol=1e-4):
            return prediction_array
        return _softmax(prediction_array)

    def predict(self, X: dict[str, Any]) -> np.ndarray:
        return self.predict_proba(X).argmax(axis=1)

    def save(self, model_dir: Path, extra_metadata: dict[str, Any] | None = None) -> None:
        model_dir.mkdir(parents=True, exist_ok=True)
        self.model_dir = model_dir
        best_checkpoint_value: str | None = None
        if self.best_checkpoint is not None:
            if self.best_checkpoint.is_absolute() and self.best_checkpoint.is_relative_to(model_dir):
                best_checkpoint_value = str(self.best_checkpoint.relative_to(model_dir))
            else:
                best_checkpoint_value = str(self.best_checkpoint)
        metadata = {
            "backend": self.backend,
            "artifact_name": self.artifact_name,
            "feature_names": self.feature_names,
            "class_names": self.class_names,
            "params": self.params,
            "best_checkpoint": best_checkpoint_value,
            "global_input_dim": self.global_input_dim,
            "input_spec": resolve_evenet_input_spec(self.params).to_dict(),
        }
        if extra_metadata:
            metadata.update(extra_metadata)
        (model_dir / "metadata.json").write_text(json.dumps(metadata, indent=2, sort_keys=True), encoding="utf-8")

    @classmethod
    def load(cls, model_dir: Path) -> "EvenetClassifierModel":
        metadata = json.loads((model_dir / "metadata.json").read_text(encoding="utf-8"))
        best_checkpoint = metadata.get("best_checkpoint")
        resolved_checkpoint = None
        if best_checkpoint:
            checkpoint_path = Path(best_checkpoint)
            resolved_checkpoint = checkpoint_path if checkpoint_path.is_absolute() else model_dir / checkpoint_path
        return cls(
            feature_names=dict(metadata["feature_names"]),
            class_names=list(metadata["class_names"]),
            params=dict(metadata.get("params", {})),
            artifact_name=str(metadata.get("artifact_name", "model.ckpt")),
            model_dir=model_dir,
            best_checkpoint=resolved_checkpoint,
            global_input_dim=metadata.get("global_input_dim"),
        )
