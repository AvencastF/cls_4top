"""Unified repository entry point."""

from __future__ import annotations

import argparse
from pathlib import Path

from src.config import load_experiment_config
from src.logging_utils import configure_logging
from src.models import load_model
from src.plotting.input_dqm import plot_input_dqm
from src.train.trainer import evaluate_with_model, prepare_training_data, train_from_config, write_dataset_summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="HWW classification workflow")
    subparsers = parser.add_subparsers(dest="command", required=True)

    def add_config_argument(subparser: argparse.ArgumentParser) -> None:
        subparser.add_argument(
            "--config",
            default="config.yaml",
            help="Path to the repository config YAML. Defaults to config.yaml.",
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


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    config = load_experiment_config(args.config)
    configure_logging(config.run.logging_level)

    if args.command == "make-dataset":
        prepared = prepare_training_data(config)
        write_dataset_summary(config.run.output_dir / "dataset", prepared.summary)
        return

    if args.command == "plot-inputs":
        prepared = prepare_training_data(config)
        plot_input_dqm(
            prepared.split.train_frame,
            prepared.split.validation_frame,
            prepared.split.features,
            prepared.split.class_names,
            config.run.output_dir / "plots" / "input_dqm",
            config.plots.input,
            style=config.plots.style,
        )
        return

    if args.command == "train":
        train_from_config(config)
        return

    if args.command == "evaluate":
        model_dir = Path(args.model_dir).resolve() if args.model_dir else config.run.output_dir / "model"
        prepared = prepare_training_data(config)
        model = load_model(model_dir)
        evaluate_with_model(model, prepared, config.run.output_dir, config)
        return

    parser.error(f"Unsupported command: {args.command}")


if __name__ == "__main__":
    main()
