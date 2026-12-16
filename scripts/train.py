#!/usr/bin/env python3
"""Compose data, model, schedule, artifacts, and the ChessLM trainer."""

from __future__ import annotations

import argparse
import math
import random
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path

import torch

from pawnstorm.checkpoint import load_training_checkpoint
from pawnstorm.dataset import ChessDataset, GameSplits, split_fingerprint
from pawnstorm.model import ChessLM, ModelSpec
from pawnstorm.pgn.lichess import LichessLoader
from pawnstorm.training import (
    LinearWarmupDecay,
    Trainer,
    TrainingConfig,
)
from pawnstorm.vocabulary import Vocabulary

_TRAINING_DEFAULTS = TrainingConfig()


class CliError(ValueError):
    """A clear user-facing composition or compatibility failure."""


def parse_args(arguments: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse runtime inputs and optional fresh-run policy overrides."""

    parser = argparse.ArgumentParser(
        description="Train ChessLM from a filtered Lichess .pgn.zst archive."
    )
    parser.add_argument("archive_path", type=Path, help="Lichess .pgn.zst archive")
    parser.add_argument(
        "--run-dir",
        type=Path,
        required=True,
        help="exclusive fresh run directory, or existing directory for --resume",
    )
    parser.add_argument(
        "--accepted-games",
        type=int,
        required=True,
        help="exact number of accepted games to load",
    )
    parser.add_argument(
        "--device",
        choices=("auto", "cpu", "mps"),
        default="auto",
        help="training device (default: prefer CUDA, then MPS, else CPU)",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="resume RUN_DIR/last.checkpoint.pt in place",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=None,
        help=f"total epochs for a fresh run (default: {_TRAINING_DEFAULTS.epochs})",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=None,
        help=f"batch size for a fresh run (default: {_TRAINING_DEFAULTS.batch_size})",
    )
    parser.add_argument(
        "--weight-decay",
        type=float,
        default=None,
        help=f"AdamW weight decay (default: {_TRAINING_DEFAULTS.weight_decay})",
    )
    parser.add_argument(
        "--max-gradient-norm",
        type=float,
        default=None,
        help=(
            f"gradient clipping norm (default: {_TRAINING_DEFAULTS.max_gradient_norm})"
        ),
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help=f"base training/shuffle seed (default: {_TRAINING_DEFAULTS.seed})",
    )
    parser.add_argument(
        "--log-every-updates",
        type=int,
        default=None,
        help=(
            "optimizer updates per train-window event "
            f"(default: {_TRAINING_DEFAULTS.log_every_updates})"
        ),
    )
    parser.add_argument(
        "--peak-learning-rate",
        type=float,
        default=None,
        help=(
            "linear schedule peak for a fresh run "
            f"(default: {LinearWarmupDecay.DEFAULT_PEAK_LEARNING_RATE})"
        ),
    )
    parser.add_argument(
        "--warmup-updates",
        type=int,
        default=None,
        help=(
            "linear warmup updates for a fresh run "
            f"(default: {LinearWarmupDecay.DEFAULT_WARMUP_UPDATES})"
        ),
    )
    args = parser.parse_args(arguments)

    if not args.archive_path.name.endswith(".pgn.zst"):
        parser.error("archive_path must end in .pgn.zst")
    if not args.archive_path.is_file():
        parser.error(f"archive_path is not a file: {args.archive_path}")
    if args.accepted_games <= 0:
        parser.error("--accepted-games must be positive")
    return args


def main(arguments: Sequence[str] | None = None) -> int:
    """Run fresh or checkpoint-driven training."""

    args = parse_args(arguments)
    try:
        _validate_run_directory(args.run_dir, resume=args.resume)
        device = _select_device(args.device)
        vocabulary = Vocabulary()
        checkpoint_path = args.run_dir / "last.checkpoint.pt"

        if args.resume:
            checkpoint = load_training_checkpoint(checkpoint_path, vocabulary)
            spec = checkpoint.model_spec
            resumed_schedule = checkpoint.schedule
            if not isinstance(resumed_schedule, LinearWarmupDecay):
                raise CliError("resume supports only LinearWarmupDecay schedules")
            _validate_resume_overrides(args, checkpoint.config, resumed_schedule)
        else:
            spec = ModelSpec(vocabulary_size=len(vocabulary))

        load_result = LichessLoader(
            maximum_sequence_length=spec.max_context_length
        ).load(args.archive_path, limit=args.accepted_games)
        if load_result.accepted_count != args.accepted_games:
            raise CliError(
                f"archive yielded {load_result.accepted_count} accepted games; "
                f"{args.accepted_games} were requested"
            )
        splits = GameSplits.from_games(load_result.games)
        if not splits.train:
            raise CliError("deterministic split contains no training games")
        fingerprint = split_fingerprint(splits)
        train_dataset = ChessDataset(splits.train, vocabulary)
        validation_dataset = ChessDataset(splits.validation, vocabulary)
        revision = _source_revision()

        print(
            f"accepted={load_result.accepted_count} train={len(splits.train)} "
            f"validation={len(splits.validation)} test={len(splits.test)}"
        )
        print(f"device={device.type} run_directory={args.run_dir}")
        print(f"split_sha256={fingerprint}")

        if args.resume:
            trainer = Trainer.resume(
                checkpoint_path,
                vocabulary=vocabulary,
                train_dataset=train_dataset,
                validation_dataset=validation_dataset,
                data_fingerprint=fingerprint,
                device=device,
                source_revision=revision,
            )
        else:
            config = _fresh_training_config(args)
            total_updates = config.epochs * math.ceil(
                len(train_dataset) / config.batch_size
            )
            schedule = LinearWarmupDecay(
                peak_learning_rate=(
                    LinearWarmupDecay.DEFAULT_PEAK_LEARNING_RATE
                    if args.peak_learning_rate is None
                    else args.peak_learning_rate
                ),
                warmup_updates=(
                    LinearWarmupDecay.DEFAULT_WARMUP_UPDATES
                    if args.warmup_updates is None
                    else args.warmup_updates
                ),
                total_updates=total_updates,
            )
            random.seed(config.seed)
            torch.manual_seed(config.seed)
            trainer = Trainer(
                model=ChessLM(spec),
                vocabulary=vocabulary,
                train_dataset=train_dataset,
                validation_dataset=validation_dataset,
                config=config,
                schedule=schedule,
                data_fingerprint=fingerprint,
                run_directory=args.run_dir,
                device=device,
                source_revision=revision,
                run_metadata={
                    "archive_path": str(args.archive_path.resolve()),
                    "accepted_game_limit": args.accepted_games,
                    "rejection_counts": load_result.rejection_counts,
                    "device_preference": args.device,
                },
            )

        result = trainer.fit()
        print(
            f"complete global_step={result.global_step} "
            f"next_epoch={result.next_epoch} "
            f"best_validation_loss={result.best_validation_loss}"
        )
        return 0
    except (ValueError, OSError, RuntimeError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1


def _fresh_training_config(args: argparse.Namespace) -> TrainingConfig:
    """Build a config from supplied options only, leaving defaults to Pydantic."""

    supplied = {
        name: value
        for name in (
            "epochs",
            "batch_size",
            "weight_decay",
            "max_gradient_norm",
            "seed",
            "log_every_updates",
        )
        if (value := getattr(args, name)) is not None
    }
    return TrainingConfig(**supplied)


def _validate_resume_overrides(
    args: argparse.Namespace,
    config: TrainingConfig,
    schedule: LinearWarmupDecay,
) -> None:
    configured_values = {
        "epochs": config.epochs,
        "batch_size": config.batch_size,
        "weight_decay": config.weight_decay,
        "max_gradient_norm": config.max_gradient_norm,
        "seed": config.seed,
        "log_every_updates": config.log_every_updates,
        "peak_learning_rate": schedule.peak_learning_rate,
        "warmup_updates": schedule.warmup_updates,
    }
    for argument_name, configured in configured_values.items():
        requested = getattr(args, argument_name)
        if requested is not None and requested != configured:
            option = "--" + argument_name.replace("_", "-")
            raise CliError(
                f"{option}={requested} conflicts with checkpoint value {configured}"
            )


def _validate_run_directory(run_directory: Path, *, resume: bool) -> None:
    if resume:
        if not run_directory.is_dir():
            raise CliError(f"resume run directory does not exist: {run_directory}")
        checkpoint_path = run_directory / "last.checkpoint.pt"
        if not checkpoint_path.is_file():
            raise CliError(f"resume checkpoint does not exist: {checkpoint_path}")
        metrics_path = run_directory / "metrics.jsonl"
        if not metrics_path.is_file():
            raise CliError(f"resume metrics log does not exist: {metrics_path}")
        return

    if run_directory.exists() and not run_directory.is_dir():
        raise CliError(f"run directory path is not a directory: {run_directory}")
    if run_directory.is_dir() and any(run_directory.iterdir()):
        raise CliError(f"fresh run directory is not empty: {run_directory}")


def _select_device(preference: str) -> torch.device:
    if preference == "cpu":
        return torch.device("cpu")
    if preference == "mps":
        if not torch.backends.mps.is_available():
            raise CliError("MPS was requested but is not available")
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _source_revision() -> str:
    try:
        completed = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return "unknown"
    return completed.stdout.strip() or "unknown"


if __name__ == "__main__":
    raise SystemExit(main())
