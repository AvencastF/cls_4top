"""Event and training weight helpers."""

from __future__ import annotations

from decimal import Decimal, getcontext
import numpy as np
import pandas as pd
from typing import Any

from src.config import WeightScopeConfig, WeightsConfig


def _normalize_weight_mode(mode: str) -> str:
    normalized = mode.strip().lower()
    aliases = {
        "raw": "raw",
        "abs": "abs",
        "absolute": "abs",
        "absolute_value": "abs",
        "zero_negative": "zero_negative",
        "ignore_negative": "zero_negative",
        "clip_negative": "zero_negative",
    }
    if normalized not in aliases:
        raise ValueError(
            f"Unsupported weights.mode '{mode}'. Supported modes: raw, abs, zero_negative."
        )
    return aliases[normalized]


def _transform_base_weight(base_weight: pd.Series, mode: str) -> pd.Series:
    normalized_mode = _normalize_weight_mode(mode)
    if normalized_mode == "raw":
        return base_weight.astype(float)
    if normalized_mode == "abs":
        return base_weight.astype(float).abs()
    return base_weight.astype(float).clip(lower=0.0)


def _apply_scope(
    base_weight: pd.Series,
    frame: pd.DataFrame,
    scope: WeightScopeConfig,
    sample_column: str,
    class_column: str,
) -> pd.Series:
    weighted = base_weight.astype(float) * float(scope.global_multiplier)
    if scope.sample_multipliers:
        weighted = weighted * frame[sample_column].map(scope.sample_multipliers).fillna(1.0)
    if scope.class_multipliers:
        weighted = weighted * frame[class_column].map(scope.class_multipliers).fillna(1.0)
    return weighted.astype(float)


def build_weight_columns(
    frame: pd.DataFrame,
    config: WeightsConfig,
    sample_column: str = "sample_name",
    class_column: str = "class_name",
) -> pd.DataFrame:
    """Build event and training weight columns from config components."""
    if config.branch not in frame.columns:
        raise KeyError(f"Configured weight branch '{config.branch}' is missing from the dataset.")

    weighted = frame.copy()
    base_weight = _transform_base_weight(
        pd.to_numeric(weighted[config.branch], errors="coerce").astype(float),
        config.mode,
    )

    weighted["event_weight"] = _apply_scope(base_weight, weighted, config.evaluation, sample_column, class_column)
    weighted["training_weight"] = _apply_scope(base_weight, weighted, config.training, sample_column, class_column)
    return weighted


def apply_training_class_balance(
    frame: pd.DataFrame,
    mode: str,
    class_column: str = "class_id",
    weight_column: str = "training_weight",
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Optionally rebalance training weights using per-class yields or counts."""
    normalized_mode = mode.lower().strip()
    mode_aliases = {
        "none": "none",
        "balanced": "equal",
        "equal": "equal",
        "effective": "effective",
        "effective_num": "effective",
        "effective_number": "effective",
    }
    if normalized_mode not in mode_aliases:
        raise ValueError(
            f"Unsupported class_balance_mode '{mode}'. Supported modes: none, equal, effective."
        )
    normalized_mode = mode_aliases[normalized_mode]
    counts = frame[class_column].value_counts().sort_index() if not frame.empty else pd.Series(dtype=int)
    label_map = (
        frame.groupby(class_column, sort=True)["class_name"].first().to_dict()
        if "class_name" in frame.columns and not frame.empty
        else {}
    )
    before_weight_sums = (
        frame.groupby(class_column, sort=True)[weight_column].sum().to_dict()
        if weight_column in frame.columns and not frame.empty
        else {}
    )
    counts_by_class = {
        str(label_map.get(class_id, class_id)): int(count) for class_id, count in counts.items()
    }
    weight_sums_before = {
        str(label_map.get(class_id, class_id)): float(value) for class_id, value in before_weight_sums.items()
    }

    if normalized_mode == "none":
        return frame.copy(), {
            "mode": "none",
            "formula": None,
            "reference_basis": None,
            "reference_values_by_class": {},
            "counts_by_class": counts_by_class,
            "multipliers_by_class": {},
            "weight_sums_before": weight_sums_before,
            "weight_sums_after": weight_sums_before,
        }

    def compute_effective_counts_from_freq_decimal(freqs: list[float], precision: int = 50) -> np.ndarray:
        """Compute effective-number class weights with decimal arithmetic for stability."""
        getcontext().prec = precision
        decimal_freqs = [Decimal(str(freq)) for freq in freqs]
        total = sum(decimal_freqs)

        if total == 0:
            raise ValueError("Total class yield is zero. Check training weights before class balancing.")

        beta = Decimal(1) - Decimal(1) / total
        effective_num: list[Decimal] = []
        for freq in decimal_freqs:
            if freq == 0:
                effective_num.append(Decimal("Infinity"))
            else:
                numerator = Decimal(1) - beta ** freq
                denominator = Decimal(1) - beta
                effective_num.append(numerator / denominator)

        weights = [Decimal(1) / value if value != 0 else Decimal(0) for value in effective_num]
        total_weight = sum(weights)
        normalized_weights = [(weight * len(decimal_freqs)) / total_weight for weight in weights]
        return np.array([float(weight) for weight in normalized_weights], dtype=float)

    balanced = frame.copy()
    ordered_class_ids = [int(class_id) for class_id in counts.index.tolist()]

    if normalized_mode == "equal":
        reference_basis = "pre_balance_sum_training_weight_by_class"
        reference_values = [float(before_weight_sums.get(class_id, 0.0)) for class_id in ordered_class_ids]
        max_freq = max(reference_values)
        multiplier_values = [max_freq / freq if freq > 0.0 else 0.0 for freq in reference_values]
        formula = "training_weight *= max(sum_training_weight_class) / sum_training_weight_class"
    else:
        reference_basis = "training_event_count_by_class"
        reference_values = [float(counts.get(class_id, 0)) for class_id in ordered_class_ids]
        multiplier_values = compute_effective_counts_from_freq_decimal(reference_values).tolist()
        formula = "training_weight *= effective-number class weight computed from training_event_count_class"

    raw_multipliers = {
        class_id: float(multiplier) for class_id, multiplier in zip(ordered_class_ids, multiplier_values, strict=False)
    }
    balanced[weight_column] = balanced[weight_column] * balanced[class_column].map(
        raw_multipliers
    )
    after_weight_sums = balanced.groupby(class_column, sort=True)[weight_column].sum().to_dict()
    return balanced, {
        "mode": normalized_mode,
        "reference_basis": reference_basis,
        "formula": formula,
        "reference_values_by_class": {
            str(label_map.get(class_id, class_id)): float(value)
            for class_id, value in zip(ordered_class_ids, reference_values, strict=False)
        },
        "counts_by_class": counts_by_class,
        "multipliers_by_class": {
            str(label_map.get(class_id, class_id)): float(value) for class_id, value in raw_multipliers.items()
        },
        "weight_sums_before": weight_sums_before,
        "weight_sums_after": {
            str(label_map.get(class_id, class_id)): float(value) for class_id, value in after_weight_sums.items()
        },
    }


def weighted_yields_by_class(
    frame: pd.DataFrame,
    class_column: str = "class_name",
    weight_column: str = "event_weight",
) -> dict[str, float]:
    """Return weighted yields per class for a dataframe."""
    if frame.empty:
        return {}
    grouped = frame.groupby(class_column, sort=False)[weight_column].sum()
    return {str(class_name): float(value) for class_name, value in grouped.items()}


def ensure_finite_weights(frame: pd.DataFrame, columns: list[str] | None = None) -> pd.DataFrame:
    """Drop rows with invalid weights."""
    weight_columns = columns or ["event_weight", "training_weight"]
    cleaned = frame.copy()
    mask = np.ones(len(cleaned), dtype=bool)
    for column in weight_columns:
        if column in cleaned.columns:
            mask &= np.isfinite(cleaned[column].to_numpy())
    return cleaned.loc[mask].copy()
