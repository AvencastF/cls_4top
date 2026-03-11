"""Abstract model interface."""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

import numpy as np


class BaseClassifierModel(ABC):
    """Common interface for classifier backends."""

    backend: str
    feature_names: list[str]
    class_names: list[str]

    @abstractmethod
    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        sample_weight: np.ndarray | None = None,
        X_validation: np.ndarray | None = None,
        y_validation: np.ndarray | None = None,
        validation_sample_weight: np.ndarray | None = None,
    ) -> dict[str, Any]:
        """Fit the model and return fit metadata."""

    @abstractmethod
    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict class ids."""

    @abstractmethod
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Predict class probabilities."""

    @abstractmethod
    def save(self, model_dir: Path, extra_metadata: dict[str, Any] | None = None) -> None:
        """Persist the model artifact."""

    @classmethod
    @abstractmethod
    def load(cls, model_dir: Path) -> "BaseClassifierModel":
        """Load a persisted model artifact."""

