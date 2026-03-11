"""Configuration loading and typed experiment settings."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import yaml

ConfigDict = dict[str, Any]


@dataclass(frozen=True)
class RunConfig:
    """Run-level settings."""

    output_dir: Path
    logging_level: str = "INFO"


@dataclass(frozen=True)
class MetadataConfig:
    """Dataset metadata and class mapping settings."""

    skip_unknown_files: bool
    filename_patterns: dict[str, str]
    sample_map_by_process: dict[str, str] = field(default_factory=dict)
    sample_map_by_dsid: dict[str, str] = field(default_factory=dict)
    sample_rules: list[dict[str, Any]] = field(default_factory=list)
    class_definitions: dict[str, dict[str, list[str]]] = field(default_factory=dict)
    active_class_definition: str = "default"


@dataclass(frozen=True)
class DatasetConfig:
    """Input data and selection settings."""

    root_dir: Path
    tree_name: str | None
    file_pattern: str
    features: list[str]
    metadata: MetadataConfig
    training_selection: str | None
    evaluation_selections: dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class WeightScopeConfig:
    """Per-scope weight multipliers."""

    global_multiplier: float = 1.0
    sample_multipliers: dict[str, float] = field(default_factory=dict)
    class_multipliers: dict[str, float] = field(default_factory=dict)


@dataclass(frozen=True)
class TrainingWeightScopeConfig(WeightScopeConfig):
    """Training-only weight options."""

    class_balance_mode: str = "none"


@dataclass(frozen=True)
class WeightsConfig:
    """Weight construction settings."""

    branch: str
    mode: str = "zero_negative"
    evaluation: WeightScopeConfig = field(default_factory=WeightScopeConfig)
    training: TrainingWeightScopeConfig = field(default_factory=TrainingWeightScopeConfig)


@dataclass(frozen=True)
class SplitConfig:
    """Train/validation split settings."""

    train_fraction: float
    shuffle: bool
    stratify: bool
    random_seed: int


@dataclass(frozen=True)
class PreprocessingConfig:
    """Feature sanitization settings."""

    replace_infinite_with_nan: bool = True
    missing_value_strategy: str = "drop"
    impute_strategy: str = "median"


@dataclass(frozen=True)
class ModelConfig:
    """Model backend settings."""

    backend: str
    artifact_name: str
    early_stopping_rounds: int | None = None
    fit_verbose: bool | int = 10
    params: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class InputPlotConfig:
    """Input DQM plot settings."""

    bins: int = 40
    density: bool = True
    range_mode: str = "percentile"
    percentiles: tuple[float, float] = (1.0, 99.0)


@dataclass(frozen=True)
class ScorePlotConfig:
    """Classifier score plot settings."""

    bins: int = 40
    density: bool = True


@dataclass(frozen=True)
class PlotConfig:
    """All plot settings."""

    input: InputPlotConfig = field(default_factory=InputPlotConfig)
    scores: ScorePlotConfig = field(default_factory=ScorePlotConfig)
    style: str = "default"


@dataclass(frozen=True)
class EvaluationConfig:
    """Evaluation settings."""

    roc_average_modes: list[str] = field(default_factory=lambda: ["macro", "weighted"])


@dataclass(frozen=True)
class ExperimentConfig:
    """Fully merged experiment configuration."""

    project_root: Path
    run_root: Path
    config_path: Path
    run: RunConfig
    dataset: DatasetConfig
    weights: WeightsConfig
    split: SplitConfig
    preprocessing: PreprocessingConfig
    model: ModelConfig
    plots: PlotConfig
    evaluation: EvaluationConfig

    def to_dict(self) -> ConfigDict:
        """Return a JSON/YAML-serializable representation."""
        payload = asdict(self)
        payload["project_root"] = str(self.project_root)
        payload["run_root"] = str(self.run_root)
        payload["config_path"] = str(self.config_path)
        payload["run"]["output_dir"] = str(self.run.output_dir)
        payload["dataset"]["root_dir"] = str(self.dataset.root_dir)
        return payload


def load_yaml(path: Path) -> ConfigDict:
    """Load a YAML file, returning an empty dict if it is empty."""
    with path.open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle) or {}


def find_project_root(start: Path) -> Path:
    """Walk parents until the repository root is found."""
    for candidate in (start.resolve(), *start.resolve().parents):
        if (candidate / ".git").exists() or (candidate / "requirements.txt").exists():
            return candidate
    return start.resolve().parent


def _resolve_run_path(value: str | Path, run_root: Path) -> Path:
    path = Path(value)
    if path.is_absolute():
        return path
    return (run_root / path).resolve()


def _build_run_config(raw: ConfigDict, run_root: Path) -> RunConfig:
    run = raw.get("run", {})
    return RunConfig(
        output_dir=_resolve_run_path(run.get("output_dir", "outputs/default"), run_root),
        logging_level=run.get("logging_level", "INFO"),
    )


def _build_metadata_config(raw: ConfigDict) -> MetadataConfig:
    metadata = raw.get("dataset", {}).get("metadata", {})
    return MetadataConfig(
        skip_unknown_files=bool(metadata.get("skip_unknown_files", False)),
        filename_patterns=dict(metadata.get("filename_patterns", {})),
        sample_map_by_process=dict(metadata.get("sample_map_by_process", {})),
        sample_map_by_dsid={str(key): value for key, value in metadata.get("sample_map_by_dsid", {}).items()},
        sample_rules=list(metadata.get("sample_rules", [])),
        class_definitions={
            definition: {label: list(samples) for label, samples in mapping.items()}
            for definition, mapping in metadata.get("class_definitions", {}).items()
        },
        active_class_definition=metadata.get("active_class_definition", "default"),
    )


def _build_dataset_config(raw: ConfigDict, run_root: Path) -> DatasetConfig:
    dataset = raw.get("dataset", {})
    return DatasetConfig(
        root_dir=_resolve_run_path(dataset.get("root_dir", "data"), run_root),
        tree_name=dataset.get("tree_name"),
        file_pattern=dataset.get("file_pattern", "*.root"),
        features=list(dataset.get("features", [])),
        metadata=_build_metadata_config(raw),
        training_selection=dataset.get("training_selection"),
        evaluation_selections=dict(dataset.get("evaluation_selections", {})),
    )


def _build_weight_scope(data: dict[str, Any]) -> WeightScopeConfig:
    return WeightScopeConfig(
        global_multiplier=float(data.get("global_multiplier", 1.0)),
        sample_multipliers={str(key): float(value) for key, value in data.get("sample_multipliers", {}).items()},
        class_multipliers={str(key): float(value) for key, value in data.get("class_multipliers", {}).items()},
    )


def _build_training_weight_scope(data: dict[str, Any]) -> TrainingWeightScopeConfig:
    return TrainingWeightScopeConfig(
        global_multiplier=float(data.get("global_multiplier", 1.0)),
        sample_multipliers={str(key): float(value) for key, value in data.get("sample_multipliers", {}).items()},
        class_multipliers={str(key): float(value) for key, value in data.get("class_multipliers", {}).items()},
        class_balance_mode=str(data.get("class_balance_mode", "none")),
    )


def _build_weights_config(raw: ConfigDict) -> WeightsConfig:
    weights = raw.get("weights", {})
    mode = weights.get("mode")
    if mode is None:
        use_absolute_value = bool(weights.get("use_absolute_value", False))
        clip_negative = bool(weights.get("clip_negative", False))
        if use_absolute_value:
            mode = "abs"
        elif clip_negative:
            mode = "zero_negative"
        else:
            mode = "raw"
    return WeightsConfig(
        branch=str(weights.get("branch", "weight_total_NOSYS")),
        mode=str(mode),
        evaluation=_build_weight_scope(dict(weights.get("evaluation", {}))),
        training=_build_training_weight_scope(dict(weights.get("training", {}))),
    )


def _build_split_config(raw: ConfigDict) -> SplitConfig:
    split = raw.get("split", {})
    return SplitConfig(
        train_fraction=float(split.get("train_fraction", 0.7)),
        shuffle=bool(split.get("shuffle", True)),
        stratify=bool(split.get("stratify", True)),
        random_seed=int(split.get("random_seed", 42)),
    )


def _build_preprocessing_config(raw: ConfigDict) -> PreprocessingConfig:
    preprocessing = raw.get("preprocessing", {})
    return PreprocessingConfig(
        replace_infinite_with_nan=bool(preprocessing.get("replace_infinite_with_nan", True)),
        missing_value_strategy=str(preprocessing.get("missing_value_strategy", "drop")),
        impute_strategy=str(preprocessing.get("impute_strategy", "median")),
    )


def _build_model_config(raw: ConfigDict) -> ModelConfig:
    model = raw.get("model", {})
    fit_verbose_raw = model.get("fit_verbose", 10)
    if isinstance(fit_verbose_raw, bool):
        fit_verbose: bool | int = fit_verbose_raw
    else:
        fit_verbose_value = int(fit_verbose_raw)
        fit_verbose = False if fit_verbose_value <= 0 else fit_verbose_value
    return ModelConfig(
        backend=str(model.get("backend", "xgboost")),
        artifact_name=str(model.get("artifact_name", "model.json")),
        early_stopping_rounds=(
            int(model["early_stopping_rounds"]) if model.get("early_stopping_rounds") is not None else None
        ),
        fit_verbose=fit_verbose,
        params=dict(model.get("params", {})),
    )


def _build_plot_config(raw: ConfigDict) -> PlotConfig:
    plots = raw.get("plots", {})
    input_config = plots.get("input", {})
    score_config = plots.get("scores", {})
    return PlotConfig(
        input=InputPlotConfig(
            bins=int(input_config.get("bins", 40)),
            density=bool(input_config.get("density", True)),
            range_mode=str(input_config.get("range_mode", "percentile")),
            percentiles=tuple(input_config.get("percentiles", [1.0, 99.0])),
        ),
        scores=ScorePlotConfig(
            bins=int(score_config.get("bins", 40)),
            density=bool(score_config.get("density", True)),
        ),
        style=str(plots.get("style", "default")),
    )


def _build_evaluation_config(raw: ConfigDict) -> EvaluationConfig:
    evaluation = raw.get("evaluation", {})
    return EvaluationConfig(
        roc_average_modes=list(evaluation.get("roc_average_modes", ["macro", "weighted"])),
    )


def _validate_config(config: ExperimentConfig) -> ExperimentConfig:
    """Validate the minimal required configuration."""
    backend = config.model.backend.lower()
    if backend == "xgboost" and not config.dataset.features:
        raise ValueError("dataset.features must contain at least one feature.")
    if not config.dataset.metadata.filename_patterns:
        raise ValueError("dataset.metadata.filename_patterns must not be empty.")
    if not config.dataset.metadata.class_definitions:
        raise ValueError("dataset.metadata.class_definitions must not be empty.")
    if config.dataset.metadata.active_class_definition not in config.dataset.metadata.class_definitions:
        raise ValueError(
            "dataset.metadata.active_class_definition must refer to a configured class definition."
        )
    if config.weights.mode not in {"raw", "abs", "zero_negative"}:
        raise ValueError("weights.mode must be one of: raw, abs, zero_negative.")
    if not 0.0 < config.split.train_fraction < 1.0:
        raise ValueError("split.train_fraction must be between 0 and 1.")
    if backend not in {"xgboost", "evenet"}:
        raise ValueError("model.backend must be one of: xgboost, evenet.")
    return config


def load_experiment_config(config_path: str | Path) -> ExperimentConfig:
    """Load and type-check an experiment config."""
    resolved_config_path = Path(config_path).resolve()
    project_root = find_project_root(resolved_config_path.parent)
    run_root = Path.cwd().resolve()
    raw = load_yaml(resolved_config_path)
    config = ExperimentConfig(
        project_root=project_root,
        run_root=run_root,
        config_path=resolved_config_path,
        run=_build_run_config(raw, run_root),
        dataset=_build_dataset_config(raw, run_root),
        weights=_build_weights_config(raw),
        split=_build_split_config(raw),
        preprocessing=_build_preprocessing_config(raw),
        model=_build_model_config(raw),
        plots=_build_plot_config(raw),
        evaluation=_build_evaluation_config(raw),
    )
    return _validate_config(config)
