"""Command-line entry point for the ChessLM match harness."""

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

import torch
from pydantic import ValidationError

from pawnstorm_harness.config import HarnessConfig, MatchSettings
from pawnstorm_harness.match import ChessMatchRunner
from pawnstorm_harness.players import ChessLMPlayer, StockfishPlayer, find_stockfish
from pawnstorm_harness.tui import BroadcastApp, WeightsPickerApp
from pawnstorm_harness.weights import discover_weights


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Watch ChessLM play Stockfish in an interactive TUI."
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path("data"),
        help="weight search root (default: data)",
    )
    parser.add_argument(
        "--weights",
        type=Path,
        help="portable .weights.pt artifact; bypasses the picker",
    )
    parser.add_argument(
        "--stockfish",
        type=Path,
        help="Stockfish executable (default: find stockfish on PATH)",
    )
    parser.add_argument(
        "--nodes",
        type=int,
        default=5_000,
        help="Stockfish play node budget (default: 5000)",
    )
    parser.add_argument(
        "--eval-nodes",
        type=int,
        default=2_000,
        help="Stockfish evaluation node budget (default: 2000)",
    )
    parser.add_argument(
        "--model-color",
        default="white",
        help="side played by ChessLM (default: white)",
    )
    parser.add_argument(
        "--delay",
        type=float,
        default=0.7,
        help="autoplay delay in seconds (default: 0.7)",
    )
    return parser


def parse_args(argv: Sequence[str] | None = None) -> HarnessConfig:
    parser = build_parser()
    namespace = parser.parse_args(argv)
    try:
        settings = MatchSettings.model_validate(
            {
                "model_color": namespace.model_color,
                "nodes": namespace.nodes,
                "eval_nodes": namespace.eval_nodes,
                "delay": namespace.delay,
            }
        )
        return HarnessConfig.model_validate(
            {
                "data_dir": namespace.data_dir,
                "weights": namespace.weights,
                "stockfish": namespace.stockfish,
                "settings": settings,
            }
        )
    except ValidationError as error:
        issue = error.errors()[0]
        field = str(issue["loc"][-1]).replace("_", "-")
        parser.error(f"--{field}: {issue['msg']}")


def main(argv: Sequence[str] | None = None) -> int:
    """Select weights, own runtime resources, and run the match frontend."""

    config = parse_args(argv)
    if not sys.stdin.isatty() or not sys.stdout.isatty():
        print(
            "error: pawnstorm-harness requires an interactive terminal", file=sys.stderr
        )
        return 2

    selected = config.weights
    while True:
        if selected is None:
            selected = WeightsPickerApp(discover_weights(config.data_dir)).run()
            if selected is None:
                return 0
        executable = find_stockfish(config.stockfish)
        device = torch.device(
            "cuda"
            if torch.cuda.is_available()
            else "mps"
            if torch.backends.mps.is_available()
            else "cpu"
        )
        model = ChessLMPlayer.load(selected, device)
        engine = StockfishPlayer.open(executable)
        runner = ChessMatchRunner(
            settings=config.settings,
            weights_path=selected,
            model=model,
            engine=engine,
        )
        try:
            change_weights = BroadcastApp(runner).run()
        finally:
            runner.close()
        if change_weights is not True:
            return 0
        selected = None


def entrypoint() -> None:
    raise SystemExit(main())
