"""Unified repository entry point."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys

from src.config import load_experiment_config
from src.logging_utils import configure_logging
from src.models import load_model
from src.train.trainer import (
    evenet_training_cache_ready,
    evaluate_with_model,
    prepare_training_data,
    train_from_config,
    write_dataset_summary,
    write_input_dqm,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="4-top same-sign multilepton classification workflow")
    subparsers = parser.add_subparsers(dest="command", required=True)

    def add_config_argument(subparser: argparse.ArgumentParser) -> None:
        subparser.add_argument(
            "--config",
            default="config_xgb.yaml",
            help="Path to the repository config YAML. Defaults to config_xgb.yaml.",
        )

    make_dataset_parser = subparsers.add_parser("make-dataset", help="Build dataset summaries only.")
    add_config_argument(make_dataset_parser)

    plot_inputs_parser = subparsers.add_parser("plot-inputs", help="Produce pre-training input DQM plots.")
    add_config_argument(plot_inputs_parser)

    train_parser = subparsers.add_parser("train", help="Train the configured classifier.")
    add_config_argument(train_parser)

    evaluate_parser = subparsers.add_parser("evaluate", help="Evaluate a saved model.")
    add_config_argument(evaluate_parser)
    evaluate_parser.add_argument(
        "--model-dir",
        default=None,
        help="Optional model directory override. Defaults to <output_dir>/model from the config.",
    )
    return parser


def _ddp_env_present() -> bool:
    return int(os.environ.get("WORLD_SIZE", "1")) > 1


def _env_rank() -> int:
    return int(os.environ.get("RANK", "0"))


def _is_primary_process() -> bool:
    return _env_rank() == 0


def _visible_cuda_device_count() -> int:
    try:
        import torch
    except ModuleNotFoundError:
        return 0
    if not torch.cuda.is_available():
        return 0
    return int(torch.cuda.device_count())


def _auto_ddp_enabled(config) -> bool:
    return bool(config.model.params.get("auto_ddp", True))


def _maybe_launch_same_node_evenet_ddp(args, config) -> None:
    if args.command != "train":
        return
    if config.model.backend.lower() != "evenet":
        return
    if not _auto_ddp_enabled(config):
        return
    if _ddp_env_present():
        return

    gpu_count = _visible_cuda_device_count()
    if gpu_count <= 1:
        return
    if not bool(config.model.params.get("cache_tensors", False)):
        return

    if not evenet_training_cache_ready(config):
        prepare_training_data(config, include_model_inputs=True)

    command = [
        sys.executable,
        "-m",
        "torch.distributed.run",
        "--standalone",
        f"--nproc_per_node={gpu_count}",
        str(Path(__file__).resolve()),
        *sys.argv[1:],
    ]
    print(
        f"Launching same-node EveNet DDP with {gpu_count} GPUs via torchrun.",
        file=sys.stderr,
    )
    os.execvpe(sys.executable, command, os.environ.copy())


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    config = load_experiment_config(args.config)
    configure_logging(config.run.logging_level)
    _maybe_launch_same_node_evenet_ddp(args, config)

    if args.command == "make-dataset":
        if _ddp_env_present() and not _is_primary_process():
            return
        prepared = prepare_training_data(config, include_model_inputs=False)
        write_dataset_summary(config.run.output_dir / "dataset", prepared.summary)
        return

    if args.command == "plot-inputs":
        if _ddp_env_present() and not _is_primary_process():
            return
        prepared = prepare_training_data(config, include_model_inputs=True)
        write_input_dqm(prepared, config.run.output_dir, config)
        return

    if args.command == "train":
        train_from_config(config)
        return

    if args.command == "evaluate":
        if _ddp_env_present() and not _is_primary_process():
            return
        model_dir = Path(args.model_dir).resolve() if args.model_dir else config.run.output_dir / "model"
        prepared = prepare_training_data(config, include_model_inputs=True)
        model = load_model(model_dir)
        evaluate_with_model(model, prepared, config.run.output_dir, config)
        return

    parser.error(f"Unsupported command: {args.command}")


if __name__ == "__main__":
    main()
