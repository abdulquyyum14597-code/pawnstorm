"""Epoch-boundary AdamW training and resume orchestration."""

import random
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import torch

from pawnstorm.checkpoint import (
    ArtifactError,
    BestState,
    EnvironmentMetadata,
    TrainingCheckpoint,
    load_training_checkpoint,
    save_portable_state,
    save_training_checkpoint,
)
from pawnstorm.checkpoint.artifact import encode_schedule
from pawnstorm.checkpoint.tensors import model_state_on_cpu
from pawnstorm.checkpoint.training import (
    SHUFFLE_POLICY,
    current_environment,
    restore_rng_state,
)
from pawnstorm.dataset import ChessDataset, TokenCollator
from pawnstorm.model import ChessLM
from pawnstorm.policy import LearningRateSchedule, TrainingConfig
from pawnstorm.training.compatibility import (
    approximate_reasons,
    validate_resume_identity,
    validate_training_identity,
)
from pawnstorm.training.epochs import train_epoch, validate_epoch
from pawnstorm.training.metrics import MetricsLog
from pawnstorm.vocabulary import Vocabulary


@dataclass(frozen=True)
class TrainingResult:
    """Durable progress after a ``Trainer.fit`` call."""

    global_step: int
    next_epoch: int
    best_validation_loss: float | None


class Trainer:
    """Own model, AdamW, durable progress, metrics, and best-selection state."""

    model: ChessLM
    optimizer: torch.optim.AdamW
    vocabulary: Vocabulary
    train_dataset: ChessDataset
    validation_dataset: ChessDataset
    config: TrainingConfig
    schedule: LearningRateSchedule
    data_fingerprint: str
    run_directory: Path
    device: torch.device
    global_step: int
    next_epoch: int
    best: BestState | None
    environment: EnvironmentMetadata
    _metrics: MetricsLog
    _collator: TokenCollator
    _pad_id: int
    _console: Callable[[str], None]

    def __init__(
        self,
        *,
        model: ChessLM,
        vocabulary: Vocabulary,
        train_dataset: ChessDataset,
        validation_dataset: ChessDataset,
        config: TrainingConfig,
        schedule: LearningRateSchedule,
        data_fingerprint: str,
        run_directory: str | Path,
        device: torch.device,
        console: Callable[[str], None] = print,
        run_metadata: dict[str, object] | None = None,
        source_revision: str = "unknown",
    ) -> None:
        """Start a fresh run with an exclusive metrics stream."""

        schedule_payload = encode_schedule(schedule)
        validate_training_identity(
            train_dataset,
            config,
            schedule.total_updates,
            data_fingerprint,
        )
        random.seed(config.seed)
        torch.manual_seed(config.seed)
        model.to(device)
        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=schedule.learning_rate(0),
            weight_decay=config.weight_decay,
        )
        run_path = Path(run_directory)
        run_path.mkdir(parents=True, exist_ok=True)
        run_id = str(uuid.uuid4())
        metrics = MetricsLog.create(run_path / "metrics.jsonl", run_id)
        environment = current_environment(device, source_revision)

        self._assign(
            model=model,
            optimizer=optimizer,
            vocabulary=vocabulary,
            train_dataset=train_dataset,
            validation_dataset=validation_dataset,
            config=config,
            schedule=schedule,
            data_fingerprint=data_fingerprint,
            run_directory=run_path,
            device=device,
            metrics=metrics,
            console=console,
            global_step=0,
            next_epoch=0,
            best=None,
            environment=environment,
        )
        metrics.append(
            {
                "event": "run",
                "run_id": run_id,
                "model_spec": model.spec.to_dict(),
                "training": config.model_dump(mode="python"),
                "schedule": schedule_payload,
                "data": {
                    "split_sha256": data_fingerprint,
                    "shuffle_policy": SHUFFLE_POLICY,
                },
                "environment": environment.to_dict(),
                "runtime": run_metadata or {},
            }
        )

    @classmethod
    def resume(
        cls,
        checkpoint_path: str | Path,
        *,
        vocabulary: Vocabulary,
        train_dataset: ChessDataset,
        validation_dataset: ChessDataset,
        data_fingerprint: str,
        device: torch.device,
        console: Callable[[str], None] = print,
        source_revision: str = "unknown",
    ) -> "Trainer":
        """Resume a strict in-place run without reconstructing training state."""

        path = Path(checkpoint_path)
        checkpoint = load_training_checkpoint(path, vocabulary)
        validate_resume_identity(
            checkpoint,
            train_dataset=train_dataset,
            validation_dataset=validation_dataset,
            data_fingerprint=data_fingerprint,
        )
        model, optimizer = cls._restore_model_and_optimizer(checkpoint, device)
        metrics = MetricsLog.resume(path.parent / "metrics.jsonl", checkpoint.metrics)
        environment = current_environment(device, source_revision)
        reasons = approximate_reasons(checkpoint.environment, environment)
        if reasons:
            console("resume is approximate: " + "; ".join(reasons))
        else:
            console(
                f"resume is exact: next_epoch={checkpoint.next_epoch} "
                f"global_step={checkpoint.global_step}"
            )

        trainer = cls.__new__(cls)
        trainer._assign(
            model=model,
            optimizer=optimizer,
            vocabulary=vocabulary,
            train_dataset=train_dataset,
            validation_dataset=validation_dataset,
            config=checkpoint.config,
            schedule=checkpoint.schedule,
            data_fingerprint=data_fingerprint,
            run_directory=path.parent,
            device=device,
            metrics=metrics,
            console=console,
            global_step=checkpoint.global_step,
            next_epoch=checkpoint.next_epoch,
            best=checkpoint.best,
            environment=environment,
        )
        if checkpoint.best is not None:
            trainer._publish_best(checkpoint.best)
        metrics.append(
            {
                "event": "resume",
                "global_step": checkpoint.global_step,
                "next_epoch": checkpoint.next_epoch,
                "continuation": "approximate" if reasons else "exact",
                "approximate_reasons": list(reasons),
                "environment": environment.to_dict(),
            }
        )
        restore_rng_state(checkpoint.rng)
        return trainer

    def fit(self, until_epoch: int | None = None) -> TrainingResult:
        """Train through the configured horizon or an absolute epoch boundary."""

        stop_epoch = self.config.epochs if until_epoch is None else until_epoch
        if (
            type(stop_epoch) is not int
            or not self.next_epoch <= stop_epoch <= self.config.epochs
        ):
            raise ValueError(
                "until_epoch must be an integer between next_epoch and config.epochs"
            )
        try:
            for epoch in range(self.next_epoch, stop_epoch):
                train_loss, train_tokens, self.global_step = train_epoch(
                    model=self.model,
                    optimizer=self.optimizer,
                    dataset=self.train_dataset,
                    collator=self._collator,
                    config=self.config,
                    schedule=self.schedule,
                    device=self.device,
                    pad_id=self._pad_id,
                    epoch=epoch,
                    global_step=self.global_step,
                    metrics=self._metrics,
                    console=self._console,
                )
                validation_loss = validate_epoch(
                    model=self.model,
                    dataset=self.validation_dataset,
                    collator=self._collator,
                    batch_size=self.config.batch_size,
                    device=self.device,
                    pad_id=self._pad_id,
                    epoch=epoch,
                    global_step=self.global_step,
                    metrics=self._metrics,
                    console=self._console,
                )
                improved = validation_loss is not None and (
                    self.best is None or validation_loss < self.best.validation_loss
                )
                if improved:
                    assert validation_loss is not None
                    self.best = BestState(
                        validation_loss=validation_loss,
                        step=self.global_step,
                        epoch=epoch,
                        model_state=model_state_on_cpu(self.model),
                    )
                self._commit_epoch(
                    epoch, train_loss, train_tokens, validation_loss, improved
                )
        finally:
            self._metrics.close()

        return TrainingResult(
            global_step=self.global_step,
            next_epoch=self.next_epoch,
            best_validation_loss=(
                None if self.best is None else self.best.validation_loss
            ),
        )

    def _commit_epoch(
        self,
        epoch: int,
        train_loss: float,
        train_tokens: int,
        validation_loss: float | None,
        improved: bool,
    ) -> None:
        self.next_epoch = epoch + 1
        self._metrics.append(
            {
                "event": "epoch_complete",
                "epoch": epoch,
                "global_step": self.global_step,
                "next_epoch": self.next_epoch,
                "train_loss_nats": train_loss,
                "train_valid_tokens": train_tokens,
                "validation_loss_nats": validation_loss,
                "improved_best": improved,
            }
        )
        durable_metrics = self._metrics.make_durable()
        save_training_checkpoint(
            self.run_directory / "last.checkpoint.pt",
            model=self.model,
            optimizer=self.optimizer,
            vocabulary=self.vocabulary,
            config=self.config,
            schedule=self.schedule,
            split_sha256=self.data_fingerprint,
            global_step=self.global_step,
            next_epoch=self.next_epoch,
            metrics=durable_metrics,
            best=self.best,
            environment=self.environment,
        )
        if improved:
            assert self.best is not None
            self._publish_best(self.best)

    def _assign(
        self,
        *,
        model: ChessLM,
        optimizer: torch.optim.AdamW,
        vocabulary: Vocabulary,
        train_dataset: ChessDataset,
        validation_dataset: ChessDataset,
        config: TrainingConfig,
        schedule: LearningRateSchedule,
        data_fingerprint: str,
        run_directory: Path,
        device: torch.device,
        metrics: MetricsLog,
        console: Callable[[str], None],
        global_step: int,
        next_epoch: int,
        best: BestState | None,
        environment: EnvironmentMetadata,
    ) -> None:
        self.model = model
        self.optimizer = optimizer
        self.vocabulary = vocabulary
        self.train_dataset = train_dataset
        self.validation_dataset = validation_dataset
        self.config = config
        self.schedule = schedule
        self.data_fingerprint = data_fingerprint
        self.run_directory = run_directory
        self.device = device
        self._metrics = metrics
        self._console = console
        self.global_step = global_step
        self.next_epoch = next_epoch
        self.best = best
        self.environment = environment
        self._collator = TokenCollator(vocabulary)
        self._pad_id = vocabulary.encode(["<pad>"])[0]

    @staticmethod
    def _restore_model_and_optimizer(
        checkpoint: TrainingCheckpoint, device: torch.device
    ) -> tuple[ChessLM, torch.optim.AdamW]:
        model = ChessLM(checkpoint.model_spec)
        try:
            model.load_state_dict(checkpoint.model_state, strict=True)
            if checkpoint.best is not None:
                model.load_state_dict(checkpoint.best.model_state, strict=True)
                model.load_state_dict(checkpoint.model_state, strict=True)
        except RuntimeError as error:
            raise ArtifactError(
                f"model or best model_state is incompatible: {error}"
            ) from error
        model.to(device)
        parameter_names = tuple(name for name, _ in model.named_parameters())
        if parameter_names != checkpoint.parameter_names:
            raise ArtifactError("ordered model parameter names do not match checkpoint")
        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=checkpoint.schedule.learning_rate(0),
            weight_decay=checkpoint.config.weight_decay,
        )
        try:
            optimizer.load_state_dict(checkpoint.optimizer_state)
        except (ValueError, RuntimeError) as error:
            raise ArtifactError(f"AdamW state is incompatible: {error}") from error
        return model, optimizer

    def _publish_best(self, best: BestState) -> None:
        save_portable_state(
            self.run_directory / "best.weights.pt",
            spec=self.model.spec,
            vocabulary=self.vocabulary,
            model_state=best.model_state,
            trained_step=best.step,
            validation_loss=best.validation_loss,
            epoch=best.epoch,
        )
