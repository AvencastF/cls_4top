"""EveNet input construction for the 4-top same-sign multilepton ntuples."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
import time
from typing import Any

import numpy as np
import pandas as pd

from src.logging_utils import get_logger

LOGGER = get_logger(__name__)

DEFAULT_EVENET_NORMALIZATION_PATH = Path(__file__).resolve().parents[2] / "assets" / "evenet" / "normalization_pretrain.pt"

EVENET_PARTICLE_FEATURE_NAMES = ["energy", "pt", "eta", "phi", "isBTag", "isLepton", "Charge"]
EVENET_GLOBAL_FEATURE_NAMES = ["met", "met_phi", "nLepton", "nbJet", "nJet", "HT", "HT_lep", "M_all", "M_leps", "M_bjets"]

DEFAULT_EVENET_BRANCHES: dict[str, str | None] = {
    "jets_pt": "jet_pt",
    "jets_eta": "jet_eta",
    "jets_phi": "jet_phi",
    "jets_energy": "jet_e",
    "jets_btag_quantile": "jet_btag_quantile",
    "leptons_pt": "lep_pt",
    "leptons_eta": "lep_eta",
    "leptons_phi": "lep_phi",
    "leptons_energy": "lep_e",
    "leptons_type": "lep_type",
    "leptons_charge": "lep_charge",
    "leptons_pdg": None,
    "nbjets": "n_bjet_wp77",
    "njets": "jet_n",
    "met": "met",
    "met_phi": "met_phi",
}


@dataclass(frozen=True)
class EvenetInputSpec:
    """Resolved EveNet input layout."""

    max_particles: int = 18
    particle_feature_names: list[str] = field(default_factory=lambda: list(EVENET_PARTICLE_FEATURE_NAMES))
    global_feature_names: list[str] = field(default_factory=lambda: list(EVENET_GLOBAL_FEATURE_NAMES))
    branches: dict[str, str | None] = field(default_factory=lambda: dict(DEFAULT_EVENET_BRANCHES))

    @property
    def feature_names(self) -> dict[str, list[str]]:
        return {
            "x": list(self.particle_feature_names),
            "globals": list(self.global_feature_names),
        }

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["normalization_path"] = str(DEFAULT_EVENET_NORMALIZATION_PATH)
        return payload


def resolve_evenet_input_spec(model_params: dict[str, Any] | None = None) -> EvenetInputSpec:
    """Build the EveNet input spec, allowing branch overrides via config."""
    params = model_params or {}
    overrides = dict(params.get("input_branches", {}))
    branches = dict(DEFAULT_EVENET_BRANCHES)
    branches.update(overrides)
    required_keys = [
        "jets_pt",
        "jets_eta",
        "jets_phi",
        "jets_energy",
        "leptons_pt",
        "leptons_eta",
        "leptons_phi",
        "leptons_energy",
        "nbjets",
        "njets",
    ]
    missing = [key for key in required_keys if not branches.get(key)]
    if missing:
        raise ValueError(f"Missing required EveNet input branch mappings: {missing}")
    if not branches.get("leptons_charge") and not branches.get("leptons_pdg"):
        raise ValueError("EveNet input construction requires either leptons_charge or leptons_pdg.")
    if not branches.get("leptons_type") and not branches.get("leptons_pdg"):
        raise ValueError("EveNet input construction requires either leptons_type or leptons_pdg.")
    return EvenetInputSpec(
        max_particles=int(params.get("max_particles", 18)),
        particle_feature_names=list(params.get("particle_feature_names", EVENET_PARTICLE_FEATURE_NAMES)),
        global_feature_names=list(params.get("global_feature_names", EVENET_GLOBAL_FEATURE_NAMES)),
        branches=branches,
    )


def required_evenet_branches(model_params: dict[str, Any] | None = None) -> list[str]:
    """Return the ntuple branches required to construct EveNet inputs."""
    spec = resolve_evenet_input_spec(model_params)
    required = [branch for branch in spec.branches.values() if branch]
    ordered: list[str] = []
    seen: set[str] = set()
    for branch in required:
        if branch not in seen:
            ordered.append(branch)
            seen.add(branch)
    return ordered


def _import_awkward() -> Any:
    try:
        import awkward as ak
    except ModuleNotFoundError as error:
        raise ModuleNotFoundError(
            "awkward is required to build EveNet inputs. Install dependencies from requirements.txt."
        ) from error
    return ak


def _ragged_series_to_ak(frame: pd.DataFrame, branch_name: str, dtype: Any) -> Any:
    ak = _import_awkward()
    return ak.values_astype(ak.Array(frame[branch_name].tolist()), dtype)


def _scalar_series(frame: pd.DataFrame, branch_name: str | None, default: float = 0.0, dtype: Any = np.float32) -> np.ndarray:
    if not branch_name:
        return np.full(len(frame), default, dtype=dtype)
    values = pd.to_numeric(frame[branch_name], errors="coerce").fillna(default)
    return values.to_numpy(dtype=dtype, copy=False)


def _charge_from_pdg(ak: Any, pdg_ids: Any) -> Any:
    return ak.values_astype(ak.where(pdg_ids > 0, -1.0, ak.where(pdg_ids < 0, 1.0, 0.0)), np.float32)


def _lepton_type_from_pdg(ak: Any, pdg_ids: Any) -> Any:
    abs_pdg = abs(pdg_ids)
    return ak.values_astype(ak.where(abs_pdg == 11, 11, ak.where(abs_pdg == 13, 13, 0)), np.int32)


def _build_particle_block(
    ak: Any,
    energies: Any,
    pts: Any,
    etas: Any,
    phis: Any,
    *,
    tag: float,
    lepton_type: float,
    charges: Any | None = None,
) -> Any:
    if charges is None:
        charges = ak.values_astype(pts * 0.0, np.float32)
    return ak.zip(
        {
            "energy": ak.values_astype(energies, np.float32),
            "pt": ak.values_astype(pts, np.float32),
            "eta": ak.values_astype(etas, np.float32),
            "phi": ak.values_astype(phis, np.float32),
            "isBTag": ak.values_astype(pts * 0.0 + tag, np.float32),
            "isLepton": ak.values_astype(pts * 0.0 + lepton_type, np.float32),
            "Charge": ak.values_astype(charges, np.float32),
        }
    )


def _ragged_invariant_mass(ak: Any, energies: Any, pts: Any, etas: Any, phis: Any) -> np.ndarray:
    px = pts * np.cos(phis)
    py = pts * np.sin(phis)
    pz = pts * np.sinh(etas)
    mass_squared = ak.sum(energies, axis=1) ** 2 - ak.sum(px, axis=1) ** 2 - ak.sum(py, axis=1) ** 2 - ak.sum(pz, axis=1) ** 2
    mass_squared = ak.where(mass_squared > 0, mass_squared, 0.0)
    return ak.to_numpy(np.sqrt(mass_squared)).astype(np.float32, copy=False)


def build_evenet_feature_batch(frame: pd.DataFrame, model_params: dict[str, Any] | None = None) -> dict[str, np.ndarray]:
    """Convert a selected dataframe into EveNet point-cloud plus global inputs."""
    ak = _import_awkward()
    spec = resolve_evenet_input_spec(model_params)
    num_events = len(frame)
    start_time = time.perf_counter()
    LOGGER.info(
        "Building EveNet feature batch for %d events with max_particles=%d and features x=%d, globals=%d",
        num_events,
        spec.max_particles,
        len(spec.particle_feature_names),
        len(spec.global_feature_names),
    )

    branches = spec.branches
    stage_start = time.perf_counter()
    jet_pts = _ragged_series_to_ak(frame, branches["jets_pt"], np.float32)
    jet_etas = _ragged_series_to_ak(frame, branches["jets_eta"], np.float32)
    jet_phis = _ragged_series_to_ak(frame, branches["jets_phi"], np.float32)
    jet_energies = _ragged_series_to_ak(frame, branches["jets_energy"], np.float32)
    jet_btag_quantiles = (
        _ragged_series_to_ak(frame, branches["jets_btag_quantile"], np.int32)
        if branches.get("jets_btag_quantile")
        else None
    )
    lep_pts = _ragged_series_to_ak(frame, branches["leptons_pt"], np.float32)
    lep_etas = _ragged_series_to_ak(frame, branches["leptons_eta"], np.float32)
    lep_phis = _ragged_series_to_ak(frame, branches["leptons_phi"], np.float32)
    lep_energies = _ragged_series_to_ak(frame, branches["leptons_energy"], np.float32)
    lep_pdgs = _ragged_series_to_ak(frame, branches["leptons_pdg"], np.int32) if branches.get("leptons_pdg") else None
    lep_types = (
        _ragged_series_to_ak(frame, branches["leptons_type"], np.int32)
        if branches.get("leptons_type")
        else _lepton_type_from_pdg(ak, lep_pdgs)
    )
    lep_charges = (
        _ragged_series_to_ak(frame, branches["leptons_charge"], np.float32)
        if branches.get("leptons_charge")
        else _charge_from_pdg(ak, lep_pdgs)
    )
    met = _scalar_series(frame, branches["met"], 0.0, np.float32)
    met_phi = _scalar_series(frame, branches["met_phi"], 0.0, np.float32)
    n_jets = _scalar_series(frame, branches["njets"], 0.0, np.float32)
    n_bjets = np.clip(_scalar_series(frame, branches["nbjets"], 0.0, np.int32), 0, None)
    LOGGER.info("Converted EveNet source branches to awkward/numpy in %.1fs", time.perf_counter() - stage_start)

    stage_start = time.perf_counter()
    jet_order = ak.argsort(jet_pts, axis=1, ascending=False)
    jet_pts = jet_pts[jet_order]
    jet_etas = jet_etas[jet_order]
    jet_phis = jet_phis[jet_order]
    jet_energies = jet_energies[jet_order]
    if jet_btag_quantiles is not None:
        jet_btag_quantiles = jet_btag_quantiles[jet_order]

    lepton_order = ak.argsort(lep_pts, axis=1, ascending=False)
    lep_pts = lep_pts[lepton_order]
    lep_etas = lep_etas[lepton_order]
    lep_phis = lep_phis[lepton_order]
    lep_energies = lep_energies[lepton_order]
    lep_types = lep_types[lepton_order]
    lep_charges = lep_charges[lepton_order]

    available_jets = ak.to_numpy(ak.num(jet_pts, axis=1)).astype(np.int32, copy=False)
    n_bjets = np.minimum(n_bjets, available_jets)
    LOGGER.info("Sorted jets/leptons and clamped b-jet counts in %.1fs", time.perf_counter() - stage_start)

    stage_start = time.perf_counter()
    abs_lepton_type = abs(lep_types)
    electron_mask = abs_lepton_type == 11
    muon_mask = abs_lepton_type == 13

    electron_block = _build_particle_block(
        ak,
        lep_energies[electron_mask],
        lep_pts[electron_mask],
        lep_etas[electron_mask],
        lep_phis[electron_mask],
        tag=0.0,
        lepton_type=1.0,
        charges=lep_charges[electron_mask],
    )
    muon_block = _build_particle_block(
        ak,
        lep_energies[muon_mask],
        lep_pts[muon_mask],
        lep_etas[muon_mask],
        lep_phis[muon_mask],
        tag=0.0,
        lepton_type=2.0,
        charges=lep_charges[muon_mask],
    )

    if jet_btag_quantiles is not None:
        btag_quantile_min = int(model_params.get("btag_quantile_min", 1) if model_params else 1)
        bjet_mask = jet_btag_quantiles >= btag_quantile_min
    else:
        jet_index = ak.local_index(jet_pts, axis=1)
        jet_index, bjet_limits = ak.broadcast_arrays(jet_index, ak.Array(n_bjets))
        bjet_mask = jet_index < bjet_limits

    bjet_block = _build_particle_block(
        ak,
        jet_energies[bjet_mask],
        jet_pts[bjet_mask],
        jet_etas[bjet_mask],
        jet_phis[bjet_mask],
        tag=1.0,
        lepton_type=0.0,
    )
    jet_block = _build_particle_block(
        ak,
        jet_energies[~bjet_mask],
        jet_pts[~bjet_mask],
        jet_etas[~bjet_mask],
        jet_phis[~bjet_mask],
        tag=0.0,
        lepton_type=0.0,
    )
    LOGGER.info("Built vectorized EveNet particle blocks in %.1fs", time.perf_counter() - stage_start)

    stage_start = time.perf_counter()
    particles = ak.concatenate([electron_block, muon_block, bjet_block, jet_block], axis=1)
    particles = particles[:, : spec.max_particles]
    particle_counts = np.minimum(ak.to_numpy(ak.num(particles, axis=1)), spec.max_particles).astype(np.int32, copy=False)
    padded_particles = ak.pad_none(particles, spec.max_particles, axis=1, clip=True)
    x = np.stack(
        [
            ak.to_numpy(ak.fill_none(padded_particles[field], 0.0)).astype(np.float32, copy=False)
            for field in ("energy", "pt", "eta", "phi", "isBTag", "isLepton", "Charge")
        ],
        axis=-1,
    )
    x_mask = np.arange(spec.max_particles, dtype=np.int32)[None, :] < particle_counts[:, None]
    LOGGER.info("Materialized EveNet x/x_mask tensors in %.1fs", time.perf_counter() - stage_start)

    stage_start = time.perf_counter()
    globals_array = np.stack(
        [
            met,
            met_phi,
            ak.to_numpy(ak.num(lep_pts, axis=1)).astype(np.float32, copy=False),
            n_bjets.astype(np.float32, copy=False),
            n_jets,
            ak.to_numpy(ak.sum(jet_pts, axis=1)).astype(np.float32, copy=False),
            ak.to_numpy(ak.sum(lep_pts, axis=1)).astype(np.float32, copy=False),
            _ragged_invariant_mass(ak, jet_energies, jet_pts, jet_etas, jet_phis),
            _ragged_invariant_mass(ak, lep_energies, lep_pts, lep_etas, lep_phis),
            _ragged_invariant_mass(ak, jet_energies[bjet_mask], jet_pts[bjet_mask], jet_etas[bjet_mask], jet_phis[bjet_mask]),
        ],
        axis=1,
    ).astype(np.float32, copy=False)
    LOGGER.info("Materialized EveNet globals tensor in %.1fs", time.perf_counter() - stage_start)

    elapsed = time.perf_counter() - start_time
    LOGGER.info("Finished EveNet feature batch for %d events in %.1fs", num_events, elapsed)
    return {
        "x": x,
        "x_mask": x_mask,
        "globals": globals_array,
    }
