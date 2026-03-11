"""Label mapping helpers."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import pandas as pd


@dataclass(frozen=True)
class LabelMapping:
    """Bidirectional class label mapping."""

    class_to_id: dict[str, int]

    @property
    def id_to_class(self) -> dict[int, str]:
        return {value: key for key, value in self.class_to_id.items()}

    @property
    def class_names(self) -> list[str]:
        return [label for label, _ in sorted(self.class_to_id.items(), key=lambda item: item[1])]


def build_label_mapping(class_names: Sequence[str]) -> LabelMapping:
    """Create a stable class-to-id mapping preserving input order."""
    return LabelMapping(class_to_id={name: index for index, name in enumerate(class_names)})


def add_label_ids(
    frame: pd.DataFrame,
    mapping: LabelMapping,
    class_column: str = "class_name",
    output_column: str = "class_id",
) -> pd.DataFrame:
    """Attach integer class ids to a dataframe."""
    mapped = frame.copy()
    mapped[output_column] = mapped[class_column].map(mapping.class_to_id)
    if mapped[output_column].isna().any():
        unknown_labels = sorted(mapped.loc[mapped[output_column].isna(), class_column].unique())
        raise ValueError(f"Encountered labels missing from the label mapping: {unknown_labels}")
    mapped[output_column] = mapped[output_column].astype(int)
    return mapped

