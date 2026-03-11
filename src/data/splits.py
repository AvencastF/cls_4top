"""Train/validation splitting utilities."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class DatasetSplit:
    """Convenience container for train/validation dataframes."""

    train_frame: pd.DataFrame
    validation_frame: pd.DataFrame
    features: list[str]
    class_names: list[str]

    @property
    def X_train(self) -> np.ndarray:
        return self.train_frame.loc[:, self.features].to_numpy(dtype=float)

    @property
    def y_train(self) -> np.ndarray:
        return self.train_frame["class_id"].to_numpy(dtype=int)

    @property
    def w_train(self) -> np.ndarray:
        return self.train_frame["training_weight"].to_numpy(dtype=float)

    @property
    def event_w_train(self) -> np.ndarray:
        return self.train_frame["event_weight"].to_numpy(dtype=float)

    @property
    def X_validation(self) -> np.ndarray:
        return self.validation_frame.loc[:, self.features].to_numpy(dtype=float)

    @property
    def y_validation(self) -> np.ndarray:
        return self.validation_frame["class_id"].to_numpy(dtype=int)

    @property
    def w_validation(self) -> np.ndarray:
        return self.validation_frame["training_weight"].to_numpy(dtype=float)

    @property
    def event_w_validation(self) -> np.ndarray:
        return self.validation_frame["event_weight"].to_numpy(dtype=float)


def train_validation_split(
    frame: pd.DataFrame,
    train_fraction: float,
    random_seed: int,
    stratify: bool = True,
    shuffle: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split a dataframe into train and validation subsets."""
    if not 0.0 < train_fraction < 1.0:
        raise ValueError(f"train_fraction must be between 0 and 1, got {train_fraction}")
    if frame.empty:
        raise ValueError("Cannot split an empty dataframe.")

    rng = np.random.default_rng(random_seed)
    if not stratify:
        indices = np.array(frame.index.to_numpy(), copy=True)
        if shuffle:
            rng.shuffle(indices)
        split_index = int(round(train_fraction * len(indices)))
        train_indices = indices[:split_index]
        validation_indices = indices[split_index:]
    else:
        train_indices: list[int] = []
        validation_indices: list[int] = []
        for _, group in frame.groupby("class_id", sort=True):
            indices = np.array(group.index.to_numpy(), copy=True)
            if shuffle:
                rng.shuffle(indices)
            if len(indices) == 1:
                group_train_count = 1
            else:
                group_train_count = int(np.floor(train_fraction * len(indices)))
                group_train_count = max(group_train_count, 1)
                group_train_count = min(group_train_count, len(indices) - 1)
            train_indices.extend(indices[:group_train_count].tolist())
            validation_indices.extend(indices[group_train_count:].tolist())

    if not validation_indices:
        raise ValueError("Validation split is empty. Adjust train_fraction or dataset composition.")

    train_frame = frame.loc[train_indices].copy()
    validation_frame = frame.loc[validation_indices].copy()
    return train_frame, validation_frame
