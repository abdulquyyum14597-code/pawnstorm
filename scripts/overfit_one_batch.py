#!/usr/bin/env python3
"""Overfit four complete Lichess games as a training-loop diagnostic."""

import argparse
import json
import math
import random
import sys
from pathlib import Path
from time import perf_counter

import torch
from torch.nn import functional as F
from torch.nn.utils import clip_grad_norm_

from pawnstorm.dataset import ChessDataset, TokenCollator
from pawnstorm.model import ChessLM, ModelSpec
from pawnstorm.pgn.lichess import LichessLoader
from pawnstorm.vocabulary import Vocabulary

_GAME_COUNT = 4
_LEARNING_RATE = 3e-4
_MAX_GRADIENT_NORM = 1.0
_SEED = 42


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments for the diagnostic."""

    parser = argparse.ArgumentParser(
        description="Overfit the first four accepted games in a Lichess archive."
    )
    parser.add_argument("archive_path", type=Path, help="Lichess .pgn.zst archive")
    parser.add_argument(
        "--max-steps",
        type=int,
        default=2_000,
        help="maximum optimizer steps (default: 2000)",
    )
    parser.add_argument(
        "--target-loss",
        type=float,
        default=0.10,
        help="successful loss threshold in nats (default: 0.10)",
    )
    parser.add_argument(
        "--report-interval",
        type=int,
        default=25,
        help="optimizer steps per timed report (default: 25)",
    )
    args = parser.parse_args()

    if not args.archive_path.name.endswith(".pgn.zst"):
        parser.error("archive_path must end in .pgn.zst")
    if not args.archive_path.is_file():
        parser.error(f"archive_path is not a file: {args.archive_path}")
    if args.max_steps <= 0:
        parser.error("--max-steps must be positive")
    if not math.isfinite(args.target_loss) or args.target_loss < 0.0:
        parser.error("--target-loss must be a finite, non-negative number")
    if args.report_interval <= 0:
        parser.error("--report-interval must be positive")

    return args


def main() -> int:
    """Run the explicit one-batch optimization loop."""

    args = parse_args()
    if not torch.backends.mps.is_available():
        print("error: MPS is required but is not available", file=sys.stderr)
        return 1

    # Dropout is the only architecture change: deterministic activations
    # make a one-batch memorization test easier to interpret.
    vocabulary = Vocabulary()
    spec = ModelSpec(vocabulary_size=len(vocabulary), dropout=0.0)
    random.seed(_SEED)
    torch.manual_seed(_SEED)

    pad_id = vocabulary.encode(["<pad>"])[0]
    load_result = LichessLoader(maximum_sequence_length=spec.max_context_length).load(
        args.archive_path, limit=_GAME_COUNT
    )
    if load_result.accepted_count != _GAME_COUNT:
        print(
            f"error: archive yielded {load_result.accepted_count} accepted complete "
            f"games; {_GAME_COUNT} are required",
            file=sys.stderr,
        )
        return 1

    # Build the single batch directly so there is no sampling, shuffling, or
    # DataLoader behavior hidden from this diagnostic.
    dataset = ChessDataset(load_result.games, vocabulary)
    collator = TokenCollator(vocabulary)
    batch = collator([dataset[index] for index in range(len(dataset))])

    device = torch.device("mps")
    input_ids = batch.input_ids.to(device)
    target_ids = batch.target_ids.to(device)
    valid_target_count = int(target_ids.ne(pad_id).sum().item())

    model = ChessLM(spec).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=_LEARNING_RATE)

    print("model_spec:")
    print(json.dumps(spec.model_dump(), indent=2, sort_keys=True))
    print(f"seed: {_SEED}")
    print(f"learning_rate: {_LEARNING_RATE}")
    print(f"max_gradient_norm: {_MAX_GRADIENT_NORM}")
    print(f"device: {device}")
    print(f"parameters: {model.parameter_count:,}")
    print(f"batch_shape: {tuple(input_ids.shape)}")
    print(f"valid_target_count: {valid_target_count}")

    with torch.no_grad():
        initial_logits = model(input_ids)
        initial_loss = F.cross_entropy(
            initial_logits.flatten(0, 1),
            target_ids.flatten(),
            ignore_index=pad_id,
        )
    reported_initial_loss = initial_loss.item()
    print(f"initial_loss: {reported_initial_loss:.6f} nats")
    if not math.isfinite(reported_initial_loss):
        print("error: model produced a non-finite initial loss", file=sys.stderr)
        return 1
    if reported_initial_loss <= args.target_loss:
        print(
            f"success: initial loss already meets the target of "
            f"{args.target_loss:.6f} nats"
        )
        return 0

    # Time complete reporting windows. Synchronizing only at their boundaries
    # avoids turning every asynchronous MPS step into a host/device round trip.
    torch.mps.synchronize()
    window_started_at = perf_counter()
    window_first_step = 1

    for step in range(1, args.max_steps + 1):
        optimizer.zero_grad(set_to_none=True)
        logits = model(input_ids)
        loss = F.cross_entropy(
            logits.flatten(0, 1), target_ids.flatten(), ignore_index=pad_id
        )
        torch.autograd.backward(loss)
        pre_clip_gradient_norm = clip_grad_norm_(
            model.parameters(), max_norm=_MAX_GRADIENT_NORM
        )
        optimizer.step()

        should_report = step % args.report_interval == 0 or step == args.max_steps
        if not should_report:
            continue

        torch.mps.synchronize()
        elapsed_seconds = perf_counter() - window_started_at
        steps_in_window = step - window_first_step + 1
        valid_tokens_per_second = valid_target_count * steps_in_window / elapsed_seconds
        reported_loss = loss.item()
        reported_gradient_norm = pre_clip_gradient_norm.item()
        print(
            f"step={step} loss={reported_loss:.6f} "
            f"pre_clip_gradient_norm={reported_gradient_norm:.6f} "
            f"elapsed_seconds={elapsed_seconds:.3f} "
            f"valid_tokens_per_second={valid_tokens_per_second:,.0f}"
        )

        # Reading scalar MPS tensors synchronizes execution, so the success
        # check deliberately occurs only at the reporting points above.
        if not math.isfinite(reported_loss):
            print("error: training produced a non-finite loss", file=sys.stderr)
            return 1
        if reported_loss <= args.target_loss:
            print(
                f"success: reached target loss {args.target_loss:.6f} nats "
                f"at step {step}"
            )
            return 0

        window_first_step = step + 1
        window_started_at = perf_counter()

    print(
        f"error: loss did not reach {args.target_loss:.6f} nats within "
        f"{args.max_steps} steps",
        file=sys.stderr,
    )
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
