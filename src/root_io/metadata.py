"""Filename-based metadata parsing and class assignment."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import re
from typing import Any

from src.config import MetadataConfig


@dataclass(frozen=True)
class FileMetadata:
    """Resolved metadata for a ROOT file."""

    file_name: str
    file_kind: str
    process: str
    dsid: str | None
    campaign: str | None
    sample_name: str | None
    class_name: str | None
    extras: dict[str, str] = field(default_factory=dict)


def build_class_names(config: MetadataConfig) -> list[str]:
    """Return the ordered class names for the active class definition."""
    try:
        return list(config.class_definitions[config.active_class_definition].keys())
    except KeyError as error:
        raise KeyError(
            f"Unknown class definition '{config.active_class_definition}'. "
            f"Available definitions: {sorted(config.class_definitions)}"
        ) from error


def resolve_class_name(sample_name: str, config: MetadataConfig) -> str | None:
    """Map a canonical sample name to a configured class."""
    class_definition = config.class_definitions.get(config.active_class_definition, {})
    for class_name, samples in class_definition.items():
        if sample_name in samples:
            return class_name
    return None


def _matches_rule(fields: dict[str, str], rule: dict[str, Any]) -> bool:
    for key, expected in rule.items():
        actual = fields.get(key)
        if actual is None:
            return False
        if isinstance(expected, (list, tuple, set)):
            if actual not in {str(item) for item in expected}:
                return False
        elif actual != str(expected):
            return False
    return True


def _resolve_sample_name(fields: dict[str, str], config: MetadataConfig) -> str | None:
    dsid = fields.get("dsid")
    process = fields.get("process")
    if dsid is not None and dsid in config.sample_map_by_dsid:
        return config.sample_map_by_dsid[dsid]
    if process is not None and process in config.sample_map_by_process:
        return config.sample_map_by_process[process]
    for sample_rule in config.sample_rules:
        if _matches_rule(fields, dict(sample_rule.get("match", {}))):
            return str(sample_rule["sample"])
    return process


def _parse_filename(file_name: str, config: MetadataConfig) -> tuple[str, dict[str, str]] | None:
    for file_kind, pattern in config.filename_patterns.items():
        match = re.match(pattern, file_name)
        if match:
            parsed = {key: str(value) for key, value in match.groupdict().items() if value is not None}
            return file_kind, parsed
    return None


def parse_file_metadata(path: Path, config: MetadataConfig) -> FileMetadata | None:
    """Parse file metadata from a path using configured regex patterns."""
    parsed = _parse_filename(path.name, config)
    if parsed is None:
        if config.skip_unknown_files:
            return None
        raise ValueError(f"Unable to parse metadata from filename: {path.name}")

    file_kind, fields = parsed
    process = fields.get("process", path.stem)
    is_data_file = file_kind == "data" or process.lower() == "data"
    if is_data_file:
        return None

    sample_name = _resolve_sample_name(fields, config)
    class_name = resolve_class_name(sample_name, config) if sample_name is not None else None

    if not is_data_file and class_name is None:
        if config.skip_unknown_files:
            return None
        raise ValueError(
            f"Unable to assign class for file {path.name}. "
            f"Resolved sample='{sample_name}', active class definition='{config.active_class_definition}'."
        )

    extras = {key: value for key, value in fields.items() if key not in {"process", "dsid", "campaign"}}
    return FileMetadata(
        file_name=path.name,
        file_kind=file_kind,
        process=process,
        dsid=fields.get("dsid"),
        campaign=fields.get("campaign"),
        sample_name=sample_name,
        class_name=class_name,
        extras=extras,
    )
