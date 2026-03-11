"""Abstract model interface."""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any


class BaseClassifierModel(ABC):
    """Common interface for classifier backends."""

    backend: str
    feature_names: Any
    class_names: list[str]

    @abstractmethod
    def fit(
        self,
        X_train: Any,
        y_train: Any,
        sample_weight: Any = None,
        X_validation: Any = None,
        y_validation: Any = None,
        validation_sample_weight: Any = None,
    ) -> dict[str, Any]:
        """Fit the model and return fit metadata."""

    @abstractmethod
    def predict(self, X: Any) -> Any:
        """Predict class ids."""

    @abstractmethod
    def predict_proba(self, X: Any) -> Any:
        """Predict class probabilities."""

    @abstractmethod
    def save(self, model_dir: Path, extra_metadata: dict[str, Any] | None = None) -> None:
        """Persist the model artifact."""

    @classmethod
    @abstractmethod
    def load(cls, model_dir: Path) -> "BaseClassifierModel":
        """Load a persisted model artifact."""
