"""ROOT tree reading helpers."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class RootReadResult:
    """Result of reading a ROOT tree into a dataframe."""

    frame: pd.DataFrame
    num_entries: int
    tree_name: str


def _import_uproot() -> Any:
    try:
        import uproot
    except ModuleNotFoundError as error:
        raise ModuleNotFoundError(
            "uproot is required to read ROOT ntuples. Install dependencies from requirements.txt."
        ) from error
    return uproot


def _import_awkward() -> Any:
    try:
        import awkward as ak
    except ModuleNotFoundError as error:
        raise ModuleNotFoundError(
            "awkward is required to read vector ROOT branches for EveNet. Install dependencies from requirements.txt."
        ) from error
    return ak


def _detect_tree_name(root_file: Any) -> str:
    tree_candidates = [key.split(";")[0] for key, value in root_file.items() if getattr(value, "classname", "") == "TTree"]
    if len(tree_candidates) == 1:
        return tree_candidates[0]
    raise ValueError(
        "Unable to infer a unique TTree. Configure dataset.tree_name explicitly. "
        f"Available TTrees: {tree_candidates}"
    )


def _branch_typename(branch: Any) -> str:
    typename = getattr(branch, "typename", "")
    if typename:
        return str(typename)
    interpretation = getattr(branch, "interpretation", None)
    return str(interpretation) if interpretation is not None else ""


def _is_scalar_branch(branch: Any) -> bool:
    typename = _branch_typename(branch).lower()
    if not typename:
        return True
    if "vector" in typename or "rvec" in typename or "std::" in typename or "[" in typename:
        return False
    scalar_tokens = (
        "bool",
        "char",
        "short",
        "int",
        "long",
        "float",
        "double",
        "uint",
        "ulong",
        "ushort",
        "uchar",
    )
    return any(token in typename for token in scalar_tokens)


def _read_with_uproot(
    path: Path,
    tree_name: str | None,
    branches: list[str],
    allow_vector_branches: bool,
) -> RootReadResult:
    uproot = _import_uproot()
    with uproot.open(path) as root_file:
        resolved_tree_name = tree_name or _detect_tree_name(root_file)
        try:
            tree = root_file[resolved_tree_name]
        except KeyError as error:
            raise KeyError(f"TTree '{resolved_tree_name}' not found in file {path}") from error
        available_branches = list(tree.keys())
        missing_branches = sorted(set(branches) - set(available_branches))
        if missing_branches:
            raise KeyError(f"Missing branches in {path.name}: {missing_branches}")
        vector_branches = [branch for branch in branches if not _is_scalar_branch(tree[branch])]
        if vector_branches and not allow_vector_branches:
            raise ValueError(
                f"Non-scalar branches requested from {path.name}: {vector_branches}. "
                "Use scalar branches or add engineered features explicitly."
            )
        use_awkward = allow_vector_branches and bool(vector_branches)
        arrays = tree.arrays(branches, library="ak" if use_awkward else "np")
        ak = _import_awkward() if use_awkward else None
        frame_dict: dict[str, Any] = {}
        for branch in branches:
            values = arrays[branch]
            if branch in vector_branches:
                assert ak is not None
                frame_dict[branch] = pd.Series(ak.to_list(values), dtype=object)
            else:
                if use_awkward:
                    assert ak is not None
                    frame_dict[branch] = np.asarray(ak.to_numpy(values))
                else:
                    frame_dict[branch] = np.asarray(values)
        frame = pd.DataFrame(frame_dict)
        return RootReadResult(
            frame=frame,
            num_entries=int(tree.num_entries),
            tree_name=resolved_tree_name,
        )


def read_root_file(path: Path, tree_name: str | None, branches: list[str], allow_vector_branches: bool = False) -> RootReadResult:
    """Read a list of scalar or vector branches from a ROOT file."""
    return _read_with_uproot(path, tree_name, branches, allow_vector_branches)
