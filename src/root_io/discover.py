"""ROOT file discovery utilities."""

from __future__ import annotations

from pathlib import Path


def discover_root_files(root_dir: Path, pattern: str = "*.root") -> list[Path]:
    """Return all matching ROOT files beneath a directory."""
    if not root_dir.exists():
        raise FileNotFoundError(f"Input data directory does not exist: {root_dir}")
    return sorted(path for path in root_dir.rglob(pattern) if path.is_file())

