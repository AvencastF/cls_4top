"""ROOT tree reading helpers."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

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
    if "vector" in typename or "std::" in typename or "[" in typename:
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


def read_root_file(path: Path, tree_name: str | None, branches: list[str]) -> RootReadResult:
    """Read a list of scalar branches from a ROOT file."""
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
        non_scalar_branches = [branch for branch in branches if not _is_scalar_branch(tree[branch])]
        if non_scalar_branches:
            raise ValueError(
                f"Non-scalar branches requested from {path.name}: {non_scalar_branches}. "
                "Use scalar branches or add engineered features explicitly."
            )
        arrays = tree.arrays(branches, library="np")
        frame = pd.DataFrame({branch: arrays[branch] for branch in branches})
        return RootReadResult(
            frame=frame,
            num_entries=int(tree.num_entries),
            tree_name=resolved_tree_name,
        )
