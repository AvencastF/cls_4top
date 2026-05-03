"""Tabular feature engineering for the 4-top same-sign multilepton ntuples."""

from __future__ import annotations

from collections.abc import Iterable
import math
import re
from typing import Any

import numpy as np
import pandas as pd

TRUTH_BRANCH_PREFIX = "truth_"

JET_BRANCHES = ["jet_pt", "jet_eta", "jet_phi", "jet_e", "jet_btag_quantile"]
LEPTON_BRANCHES = ["lep_pt", "lep_eta", "lep_phi", "lep_e", "lep_charge", "lep_type"]
RECO_VECTOR_BRANCHES = {
    *JET_BRANCHES,
    "jet_jvt",
    "jet_fjvt",
    "largeRJet_pt",
    "largeRJet_eta",
    "largeRJet_phi",
    "largeRJet_e",
    "largeRJet_m",
    "largeRJet_D2",
    "jet_pt_jer1",
    "jet_pt_jer2",
    *LEPTON_BRANCHES,
    "lep_ptvarcone30",
    "lep_topoetcone20",
    "lep_z0",
    "lep_d0",
    "lep_d0sig",
    "lep_isTightID",
    "lep_isMediumID",
    "lep_isLooseID",
    "lep_isTightIso",
    "lep_isLooseIso",
    "lep_isTrigMatched",
    "photon_pt",
    "photon_eta",
    "photon_phi",
    "photon_e",
    "photon_ptcone20",
    "photon_topoetcone40",
    "photon_isLooseID",
    "photon_isTightID",
    "photon_isLooseIso",
    "photon_isTightIso",
    "tau_pt",
    "tau_eta",
    "tau_phi",
    "tau_e",
    "tau_charge",
    "tau_nTracks",
    "tau_isTight",
    "tau_RNNJetScore",
    "tau_RNNEleScore",
}

_OBJECT_FEATURE_PATTERN = re.compile(r"^(jet|lep)([1-9][0-9]*)_(pt|eta|phi|e|btag_quantile|charge|type)$")
_SAME_COLLECTION_PAIR_PATTERN = re.compile(r"^(m|dr|dphi|deta)_(jj|ll)_([1-9][0-9]*)([1-9][0-9]*)$")
_JET_LEPTON_PAIR_PATTERN = re.compile(r"^(m|dr|dphi|deta)_j([1-9][0-9]*)l([1-9][0-9]*)$")
_BTAG_COUNT_PATTERN = re.compile(r"^n_btag_quantile_ge([1-5])$")

_EXACT_FEATURE_SOURCES: dict[str, list[str]] = {
    "ht_jets": ["jet_pt"],
    "ht_leps": ["lep_pt"],
    "st": ["jet_pt", "lep_pt", "met"],
    "met_over_st": ["jet_pt", "lep_pt", "met"],
    "m_jets": ["jet_pt", "jet_eta", "jet_phi", "jet_e"],
    "m_leps": ["lep_pt", "lep_eta", "lep_phi", "lep_e"],
    "m_visible": ["jet_pt", "jet_eta", "jet_phi", "jet_e", "lep_pt", "lep_eta", "lep_phi", "lep_e"],
    "lep_charge_sum": ["lep_charge"],
    "lep_charge_product": ["lep_charge"],
    "n_electrons": ["lep_type"],
    "n_muons": ["lep_type"],
}


def _unique_preserving_order(values: Iterable[str]) -> list[str]:
    ordered: list[str] = []
    seen: set[str] = set()
    for value in values:
        if value not in seen:
            ordered.append(value)
            seen.add(value)
    return ordered


def _object_feature_sources(match: re.Match[str]) -> list[str]:
    collection, _, field = match.groups()
    if collection == "jet":
        return [f"jet_{field}"] if field != "btag_quantile" else ["jet_btag_quantile"]
    return [f"lep_{field}"]


def _pair_feature_sources(kind: str, variable: str) -> list[str]:
    collection_branches = JET_BRANCHES if kind == "jj" else LEPTON_BRANCHES
    if variable == "m":
        suffixes = ("pt", "eta", "phi", "e")
    elif variable == "deta":
        suffixes = ("eta",)
    else:
        suffixes = ("eta", "phi")
    return [branch for branch in collection_branches for suffix in suffixes if branch.endswith(f"_{suffix}")]


def tabular_feature_source_branches(feature: str) -> list[str]:
    """Return source ROOT branches for an engineered tabular feature.

    Direct scalar ROOT branches are not returned here; callers should request
    the feature itself when this returns an empty list.
    """
    if feature in _EXACT_FEATURE_SOURCES:
        return list(_EXACT_FEATURE_SOURCES[feature])

    object_match = _OBJECT_FEATURE_PATTERN.match(feature)
    if object_match:
        return _object_feature_sources(object_match)

    pair_match = _SAME_COLLECTION_PAIR_PATTERN.match(feature)
    if pair_match:
        variable, kind, _, _ = pair_match.groups()
        return _pair_feature_sources(kind, variable)

    jet_lepton_match = _JET_LEPTON_PAIR_PATTERN.match(feature)
    if jet_lepton_match:
        variable, _, _ = jet_lepton_match.groups()
        if variable == "m":
            suffixes = ("pt", "eta", "phi", "e")
        elif variable == "deta":
            suffixes = ("eta",)
        else:
            suffixes = ("eta", "phi")
        return [f"jet_{suffix}" for suffix in suffixes] + [f"lep_{suffix}" for suffix in suffixes]

    btag_match = _BTAG_COUNT_PATTERN.match(feature)
    if btag_match:
        return ["jet_btag_quantile"]

    return []


def is_engineered_tabular_feature(feature: str) -> bool:
    """Return whether a feature name is produced by this module."""
    return bool(tabular_feature_source_branches(feature))


def required_tabular_branches(features: Iterable[str]) -> list[str]:
    """Return ROOT branches required for direct and engineered tabular features."""
    required: list[str] = []
    for feature in features:
        sources = tabular_feature_source_branches(feature)
        required.extend(sources if sources else [feature])
    return _unique_preserving_order(required)


def has_engineered_tabular_features(features: Iterable[str]) -> bool:
    """Return whether any configured final feature needs vector-branch engineering."""
    return any(is_engineered_tabular_feature(feature) for feature in features)


def validate_no_truth_branches(branches: Iterable[str], *, context: str) -> None:
    """Reject truth branches in a classification-only configuration."""
    truth_branches = sorted({branch for branch in branches if branch.startswith(TRUTH_BRANCH_PREFIX)})
    if truth_branches:
        raise ValueError(
            f"Truth branches are not allowed for {context}: {truth_branches}. "
            "Use reconstructed branches or engineered features built from reconstructed objects."
        )


def validate_tabular_columns(columns: Iterable[str]) -> None:
    """Reject unsupported direct vector and truth columns for tabular models."""
    column_list = list(columns)
    validate_no_truth_branches(column_list, context="tabular model columns")
    direct_vectors = sorted(
        column for column in column_list
        if column in RECO_VECTOR_BRANCHES and not is_engineered_tabular_feature(column)
    )
    if direct_vectors:
        raise ValueError(
            "Direct RVec branches cannot be used as tabular model columns: "
            f"{direct_vectors}. Use scalar branches or add engineered features in src/data/tabular_features.py."
        )


def _as_float_array(value: Any) -> np.ndarray:
    if value is None:
        return np.array([], dtype=np.float32)
    if isinstance(value, float) and math.isnan(value):
        return np.array([], dtype=np.float32)
    return np.asarray(value, dtype=np.float32)


def _as_int_array(value: Any) -> np.ndarray:
    if value is None:
        return np.array([], dtype=np.int32)
    if isinstance(value, float) and math.isnan(value):
        return np.array([], dtype=np.int32)
    return np.asarray(value, dtype=np.int32)


def _sorted_collection(row: pd.Series, *, prefix: str) -> dict[str, np.ndarray]:
    if prefix == "jet":
        fields = {
            "pt": _as_float_array(row.get("jet_pt")),
            "eta": _as_float_array(row.get("jet_eta")),
            "phi": _as_float_array(row.get("jet_phi")),
            "e": _as_float_array(row.get("jet_e")),
            "btag_quantile": _as_int_array(row.get("jet_btag_quantile")),
        }
    else:
        fields = {
            "pt": _as_float_array(row.get("lep_pt")),
            "eta": _as_float_array(row.get("lep_eta")),
            "phi": _as_float_array(row.get("lep_phi")),
            "e": _as_float_array(row.get("lep_e")),
            "charge": _as_int_array(row.get("lep_charge")),
            "type": _as_int_array(row.get("lep_type")),
        }
    if not fields["pt"].size:
        return fields

    size = fields["pt"].size
    for name, values in fields.items():
        if values.size >= size:
            fields[name] = values[:size]
            continue
        fill_value = 0 if name in {"btag_quantile", "charge", "type"} else np.nan
        padded = np.full(size, fill_value, dtype=values.dtype if values.size else np.float32)
        if values.size:
            padded[: values.size] = values
        fields[name] = padded
    order = np.argsort(fields["pt"])[::-1]
    return {name: values[order] for name, values in fields.items()}


def _event_payload(row: pd.Series) -> dict[str, Any]:
    jets = _sorted_collection(row, prefix="jet")
    leptons = _sorted_collection(row, prefix="lep")
    ht_jets = float(np.sum(jets["pt"], dtype=np.float64))
    ht_leps = float(np.sum(leptons["pt"], dtype=np.float64))
    try:
        met = float(row.get("met", 0.0))
    except (TypeError, ValueError):
        met = 0.0
    if not math.isfinite(met):
        met = 0.0
    st = ht_jets + ht_leps + met
    return {
        "jet": jets,
        "lep": leptons,
        "ht_jets": ht_jets,
        "ht_leps": ht_leps,
        "met": met,
        "st": st,
    }


def _value_at(collection: dict[str, np.ndarray], field: str, index: int) -> float:
    values = collection.get(field)
    if values is None or len(values) <= index:
        return float("nan")
    return float(values[index])


def _delta_phi(phi_a: float, phi_b: float) -> float:
    return float((phi_a - phi_b + math.pi) % (2.0 * math.pi) - math.pi)


def _p4(collection: dict[str, np.ndarray], index: int) -> tuple[float, float, float, float] | None:
    pt = _value_at(collection, "pt", index)
    eta = _value_at(collection, "eta", index)
    phi = _value_at(collection, "phi", index)
    energy = _value_at(collection, "e", index)
    if any(math.isnan(value) for value in (pt, eta, phi, energy)):
        return None
    return energy, pt * math.cos(phi), pt * math.sin(phi), pt * math.sinh(eta)


def _mass(p4s: Iterable[tuple[float, float, float, float]]) -> float:
    total_e = total_px = total_py = total_pz = 0.0
    count = 0
    for energy, px, py, pz in p4s:
        total_e += energy
        total_px += px
        total_py += py
        total_pz += pz
        count += 1
    if count == 0:
        return float("nan")
    mass_squared = total_e**2 - total_px**2 - total_py**2 - total_pz**2
    return float(math.sqrt(max(mass_squared, 0.0)))


def _collection_mass(collection: dict[str, np.ndarray]) -> float:
    return _mass(p4 for index in range(len(collection["pt"])) if (p4 := _p4(collection, index)) is not None)


def _pair_feature(
    variable: str,
    first: dict[str, np.ndarray],
    first_index: int,
    second: dict[str, np.ndarray],
    second_index: int,
) -> float:
    if variable == "m":
        first_p4 = _p4(first, first_index)
        second_p4 = _p4(second, second_index)
        if first_p4 is None or second_p4 is None:
            return float("nan")
        return _mass((first_p4, second_p4))

    first_eta = _value_at(first, "eta", first_index)
    second_eta = _value_at(second, "eta", second_index)
    if math.isnan(first_eta) or math.isnan(second_eta):
        return float("nan")
    deta = first_eta - second_eta
    if variable == "deta":
        return float(deta)

    first_phi = _value_at(first, "phi", first_index)
    second_phi = _value_at(second, "phi", second_index)
    if math.isnan(first_phi) or math.isnan(second_phi):
        return float("nan")
    dphi = _delta_phi(first_phi, second_phi)
    if variable == "dphi":
        return float(dphi)
    return float(math.hypot(deta, dphi))


def _compute_feature(payload: dict[str, Any], feature: str) -> float:
    if feature == "ht_jets":
        return payload["ht_jets"]
    if feature == "ht_leps":
        return payload["ht_leps"]
    if feature == "st":
        return payload["st"]
    if feature == "met_over_st":
        return float(payload["met"] / payload["st"]) if payload["st"] > 0.0 else float("nan")
    if feature == "m_jets":
        return _collection_mass(payload["jet"])
    if feature == "m_leps":
        return _collection_mass(payload["lep"])
    if feature == "m_visible":
        return _mass(
            [
                *[p4 for index in range(len(payload["jet"]["pt"])) if (p4 := _p4(payload["jet"], index)) is not None],
                *[p4 for index in range(len(payload["lep"]["pt"])) if (p4 := _p4(payload["lep"], index)) is not None],
            ]
        )
    if feature == "lep_charge_sum":
        return float(np.sum(payload["lep"]["charge"], dtype=np.float64))
    if feature == "lep_charge_product":
        charges = payload["lep"]["charge"]
        return float(np.prod(charges[:2], dtype=np.float64)) if len(charges) >= 2 else float("nan")
    if feature == "n_electrons":
        return float(np.sum(np.abs(payload["lep"]["type"]) == 11))
    if feature == "n_muons":
        return float(np.sum(np.abs(payload["lep"]["type"]) == 13))

    object_match = _OBJECT_FEATURE_PATTERN.match(feature)
    if object_match:
        collection_name, index, field = object_match.groups()
        return _value_at(payload[collection_name], field, int(index) - 1)

    pair_match = _SAME_COLLECTION_PAIR_PATTERN.match(feature)
    if pair_match:
        variable, kind, first_index, second_index = pair_match.groups()
        collection = payload["jet"] if kind == "jj" else payload["lep"]
        return _pair_feature(variable, collection, int(first_index) - 1, collection, int(second_index) - 1)

    jet_lepton_match = _JET_LEPTON_PAIR_PATTERN.match(feature)
    if jet_lepton_match:
        variable, jet_index, lepton_index = jet_lepton_match.groups()
        return _pair_feature(variable, payload["jet"], int(jet_index) - 1, payload["lep"], int(lepton_index) - 1)

    btag_match = _BTAG_COUNT_PATTERN.match(feature)
    if btag_match:
        threshold = int(btag_match.group(1))
        return float(np.sum(payload["jet"]["btag_quantile"] >= threshold))

    raise KeyError(f"Unknown engineered tabular feature: {feature}")


def add_tabular_features(frame: pd.DataFrame, requested_features: Iterable[str]) -> pd.DataFrame:
    """Add requested engineered tabular features to a dataframe.

    Direct scalar ROOT branches are left unchanged. Leading-object features are
    computed after sorting jets and leptons by descending pT per event.
    """
    engineered_features = [feature for feature in requested_features if is_engineered_tabular_feature(feature)]
    if not engineered_features:
        return frame

    validate_no_truth_branches(engineered_features, context="engineered tabular features")
    payloads = [_event_payload(row) for _, row in frame.iterrows()]
    enriched = frame.copy()
    for feature in _unique_preserving_order(engineered_features):
        enriched[feature] = [_compute_feature(payload, feature) for payload in payloads]
    return enriched
