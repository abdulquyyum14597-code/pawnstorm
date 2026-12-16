"""Deterministic data loading, training epochs, and validation."""

import json
import math
from collections.abc import Callable
from time import perf_counter
from typing import cast

import torch
from torch.nn.utils import clip_grad_norm_
from torch.utils.data import DataLoader

from pawnstorm.dataset import ChessDataset, TokenBatch, TokenCollator
from pawnstorm.model import ChessLM
from pawnstorm.policy import LearningRateSchedule, TrainingConfig
from pawnstorm.training.loss import token_cross_entropy
from pawnstorm.training.metrics import MetricsLog


def train_epoch(
    *,
    model: ChessLM,
    optimizer: torch.optim.AdamW,
    dataset: ChessDataset,
    collator: TokenCollator,
    config: TrainingConfig,
    schedule: LearningRateSchedule,
    device: torch.device,
    pad_id: int,
    epoch: int,
    global_step: int,
    metrics: MetricsLog,
    console: Callable[[str], None],
) -> tuple[float, int, int]:
    """Train one deterministic epoch and return loss, token count, and step."""

    model.train()
    loader = epoch_loader(
        dataset,
        collator,
        batch_size=config.batch_size,
        seed=config.seed,
        epoch=epoch,
    )
    epoch_loss_sum = torch.zeros((), device=device)
    epoch_valid_tokens = torch.zeros((), dtype=torch.long, device=device)
    window_loss_sum = torch.zeros((), device=device)
    window_valid_tokens = torch.zeros((), dtype=torch.long, device=device)
    window_first_step = global_step + 1
    synchronize(device)
    window_started_at = perf_counter()

    for batch_index, batch in enumerate(loader):
        inputs = batch.input_ids.to(device)
        targets = batch.target_ids.to(device)
        learning_rate = schedule.learning_rate(global_step)
        set_learning_rate(optimizer, learning_rate)

        optimizer.zero_grad(set_to_none=True)
        logits = model(inputs)
        loss_sum, valid_tokens = token_cross_entropy(logits, targets, pad_id)
        torch.autograd.backward(loss_sum / valid_tokens)
        gradient_norm = clip_grad_norm_(model.parameters(), config.max_gradient_norm)
        optimizer.step()
        global_step += 1

        detached_loss = loss_sum.detach()
        detached_tokens = valid_tokens.detach()
        epoch_loss_sum += detached_loss
        epoch_valid_tokens += detached_tokens
        window_loss_sum += detached_loss
        window_valid_tokens += detached_tokens

        should_report = (
            global_step % config.log_every_updates == 0
            or batch_index + 1 == len(loader)
        )
        if should_report:
            synchronize(device)
            elapsed = perf_counter() - window_started_at
            token_count = int(window_valid_tokens.item())
            loss_nats = float(window_loss_sum.item()) / token_count
            if not math.isfinite(loss_nats):
                raise RuntimeError("training produced non-finite loss")
            event: dict[str, object] = {
                "event": "train_window",
                "epoch": epoch,
                "first_step": window_first_step,
                "global_step": global_step,
                "loss_nats": loss_nats,
                "valid_tokens": token_count,
                "learning_rate": learning_rate,
                "pre_clip_gradient_norm": float(gradient_norm.item()),
                "elapsed_seconds": elapsed,
                "valid_tokens_per_second": token_count / elapsed,
            }
            metrics.append(event)
            console(json.dumps(event, sort_keys=True))
            window_loss_sum.zero_()
            window_valid_tokens.zero_()
            window_first_step = global_step + 1
            window_started_at = perf_counter()

    total_tokens = int(epoch_valid_tokens.item())
    return float(epoch_loss_sum.item()) / total_tokens, total_tokens, global_step


def validate_epoch(
    *,
    model: ChessLM,
    dataset: ChessDataset,
    collator: TokenCollator,
    batch_size: int,
    device: torch.device,
    pad_id: int,
    epoch: int,
    global_step: int,
    metrics: MetricsLog,
    console: Callable[[str], None],
) -> float | None:
    """Evaluate one ordered validation epoch with token-weighted loss."""

    if len(dataset) == 0:
        return None
    model.eval()
    loader = cast(
        DataLoader[TokenBatch],
        DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=0,
            drop_last=False,
            collate_fn=collator,
        ),
    )
    total_loss_sum = torch.zeros((), device=device)
    total_valid_tokens = torch.zeros((), dtype=torch.long, device=device)
    synchronize(device)
    started_at = perf_counter()
    with torch.no_grad():
        for batch in loader:
            inputs = batch.input_ids.to(device)
            targets = batch.target_ids.to(device)
            loss_sum, valid_tokens = token_cross_entropy(model(inputs), targets, pad_id)
            total_loss_sum += loss_sum
            total_valid_tokens += valid_tokens
    synchronize(device)
    elapsed = perf_counter() - started_at
    token_count = int(total_valid_tokens.item())
    validation_loss = float(total_loss_sum.item()) / token_count
    if not math.isfinite(validation_loss):
        raise RuntimeError("validation produced non-finite loss")
    event: dict[str, object] = {
        "event": "validation",
        "epoch": epoch,
        "global_step": global_step,
        "loss_nats": validation_loss,
        "valid_tokens": token_count,
        "elapsed_seconds": elapsed,
        "valid_tokens_per_second": token_count / elapsed,
    }
    metrics.append(event)
    console(json.dumps(event, sort_keys=True))
    return validation_loss


def epoch_loader(
    dataset: ChessDataset,
    collator: TokenCollator,
    *,
    batch_size: int,
    seed: int,
    epoch: int,
) -> DataLoader[TokenBatch]:
    generator = torch.Generator()
    generator.manual_seed((seed + epoch) % (2**63))
    return cast(
        DataLoader[TokenBatch],
        DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=True,
            generator=generator,
            num_workers=0,
            drop_last=False,
            collate_fn=collator,
        ),
    )


def set_learning_rate(optimizer: torch.optim.AdamW, learning_rate: float) -> None:
    for parameter_group in optimizer.param_groups:
        parameter_group["lr"] = learning_rate


def synchronize(device: torch.device) -> None:
    if device.type == "mps":
        torch.mps.synchronize()
