import inspect
import math
import random
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from pawnstorm.checkpoint import ArtifactError, load_training_checkpoint
from pawnstorm.dataset import ChessDataset, GameSplits, split_fingerprint
from pawnstorm.game import Game, GameResult
from pawnstorm.model import ChessLM, ModelSpec
from pawnstorm.training import (
    LinearWarmupDecay,
    Trainer,
    TrainingConfig,
    token_cross_entropy,
)
from pawnstorm.training import trainer as trainer_module
from pawnstorm.vocabulary import Vocabulary


def make_splits() -> GameSplits:
    train = (
        Game("t1", ("e2e4", "e7e5"), GameResult.WHITE_WIN),
        Game("t2", ("d2d4",), GameResult.DRAW),
        Game("t3", ("c2c4", "e7e6", "g1f3"), GameResult.BLACK_WIN),
        Game("t4", ("g1f3", "d7d5"), GameResult.DRAW),
        Game("t5", ("e2e4", "c7c5", "g1f3", "d7d6"), GameResult.WHITE_WIN),
    )
    validation = (
        Game("v1", ("d2d4", "d7d5"), GameResult.DRAW),
        Game("v2", ("e2e4",), GameResult.BLACK_WIN),
    )
    return GameSplits(train=train, validation=validation, test=())


def tiny_spec(vocabulary: Vocabulary) -> ModelSpec:
    return ModelSpec(
        vocabulary_size=len(vocabulary),
        max_context_length=8,
        model_dimension=8,
        num_heads=2,
        num_layers=1,
        feed_forward_size=16,
        dropout=0.25,
    )


def create_trainer(run_directory: Path, seed: int = 91) -> Trainer:
    vocabulary = Vocabulary()
    splits = make_splits()
    config = TrainingConfig(
        epochs=2,
        batch_size=2,
        weight_decay=0.01,
        max_gradient_norm=1.0,
        seed=seed,
        log_every_updates=2,
    )
    schedule = LinearWarmupDecay(
        peak_learning_rate=1e-3,
        warmup_updates=1,
        total_updates=6,
    )
    random.seed(seed)
    torch.manual_seed(seed)
    return Trainer(
        model=ChessLM(tiny_spec(vocabulary)),
        vocabulary=vocabulary,
        train_dataset=ChessDataset(splits.train, vocabulary),
        validation_dataset=ChessDataset(splits.validation, vocabulary),
        config=config,
        schedule=schedule,
        data_fingerprint=split_fingerprint(splits),
        run_directory=run_directory,
        device=torch.device("cpu"),
        console=lambda _: None,
    )


def test_token_cross_entropy_returns_valid_token_sum_and_count() -> None:
    logits = torch.tensor([[[0.0, 0.0], [math.log(3.0), 0.0], [100.0, -100.0]]])
    targets = torch.tensor([[0, 0, 1]])

    loss_sum, valid_tokens = token_cross_entropy(logits, targets, pad_id=1)

    assert loss_sum.item() == pytest.approx(math.log(2.0) + math.log(4.0 / 3.0))
    assert valid_tokens.item() == 2


def test_schedule_artifact_policy_stays_outside_trainer(tmp_path: Path) -> None:
    class UnsupportedFixedSchedule:
        def learning_rate(self, completed_updates: int) -> float:
            return 1e-3

    vocabulary = Vocabulary()
    splits = make_splits()
    run_directory = tmp_path / "unsupported"

    assert "LinearWarmupDecay" not in inspect.getsource(trainer_module)
    with pytest.raises(ValueError, match="version-one schedule codec"):
        Trainer(
            model=ChessLM(tiny_spec(vocabulary)),
            vocabulary=vocabulary,
            train_dataset=ChessDataset(splits.train, vocabulary),
            validation_dataset=ChessDataset(splits.validation, vocabulary),
            config=TrainingConfig(epochs=1, batch_size=2),
            schedule=UnsupportedFixedSchedule(),
            data_fingerprint=split_fingerprint(splits),
            run_directory=run_directory,
            device=torch.device("cpu"),
            console=lambda _: None,
        )

    assert not run_directory.exists()


def test_cpu_epoch_checkpoint_resume_matches_uninterrupted_with_dropout_and_shuffle(
    tmp_path: Path,
) -> None:
    uninterrupted_run = tmp_path / "uninterrupted"
    resumed_run = tmp_path / "resumed"

    create_trainer(uninterrupted_run).fit()
    create_trainer(resumed_run).fit(until_epoch=1)

    metrics_path = resumed_run / "metrics.jsonl"
    durable_metrics = metrics_path.read_bytes()
    with metrics_path.open("ab") as metrics:
        metrics.write(b'{"event":"abandoned"}\n')
    best_path = resumed_run / "best.weights.pt"
    best_path.unlink()

    vocabulary = Vocabulary()
    splits = make_splits()
    resumed = Trainer.resume(
        resumed_run / "last.checkpoint.pt",
        vocabulary=vocabulary,
        train_dataset=ChessDataset(splits.train, vocabulary),
        validation_dataset=ChessDataset(splits.validation, vocabulary),
        data_fingerprint=split_fingerprint(splits),
        device=torch.device("cpu"),
        console=lambda _: None,
    )
    assert metrics_path.read_bytes().startswith(durable_metrics)
    assert b"abandoned" not in metrics_path.read_bytes()
    assert best_path.is_file()
    resumed.fit()

    uninterrupted = load_training_checkpoint(
        uninterrupted_run / "last.checkpoint.pt", vocabulary
    )
    continued = load_training_checkpoint(resumed_run / "last.checkpoint.pt", vocabulary)

    assert uninterrupted.global_step == continued.global_step == 6
    assert uninterrupted.next_epoch == continued.next_epoch == 2
    assert uninterrupted.best is not None
    assert continued.best is not None
    assert uninterrupted.best.validation_loss == continued.best.validation_loss
    for name, expected in uninterrupted.model_state.items():
        assert torch.equal(continued.model_state[name], expected), name


def test_artifacts_load_weights_only_in_fresh_processes(tmp_path: Path) -> None:
    run_directory = tmp_path / "safe-artifacts"
    create_trainer(run_directory).fit(until_epoch=1)

    for name in ("last.checkpoint.pt", "best.weights.pt"):
        artifact_path = run_directory / name
        completed = subprocess.run(
            [
                sys.executable,
                "-c",
                (
                    "import sys, torch; "
                    "value = torch.load(sys.argv[1], map_location='cpu', "
                    "weights_only=True); assert type(value) is dict"
                ),
                str(artifact_path),
            ],
            check=False,
            capture_output=True,
            text=True,
        )
        assert completed.returncode == 0, completed.stderr


def test_resume_rejects_different_ordered_dataset_identity(tmp_path: Path) -> None:
    run_directory = tmp_path / "run"
    create_trainer(run_directory).fit(until_epoch=1)
    vocabulary = Vocabulary()
    splits = make_splits()
    reordered = GameSplits(
        train=tuple(reversed(splits.train)),
        validation=splits.validation,
        test=splits.test,
    )

    with pytest.raises(ArtifactError, match="dataset"):
        Trainer.resume(
            run_directory / "last.checkpoint.pt",
            vocabulary=vocabulary,
            train_dataset=ChessDataset(reordered.train, vocabulary),
            validation_dataset=ChessDataset(reordered.validation, vocabulary),
            data_fingerprint=split_fingerprint(reordered),
            device=torch.device("cpu"),
            console=lambda _: None,
        )


def test_cross_version_resume_is_explicitly_approximate(tmp_path: Path) -> None:
    run_directory = tmp_path / "run"
    create_trainer(run_directory).fit(until_epoch=1)
    checkpoint_path = run_directory / "last.checkpoint.pt"
    payload = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    payload["environment"]["torch_version"] = "different-version"
    torch.save(payload, checkpoint_path)
    vocabulary = Vocabulary()
    splits = make_splits()
    messages: list[str] = []

    trainer = Trainer.resume(
        checkpoint_path,
        vocabulary=vocabulary,
        train_dataset=ChessDataset(splits.train, vocabulary),
        validation_dataset=ChessDataset(splits.validation, vocabulary),
        data_fingerprint=split_fingerprint(splits),
        device=torch.device("cpu"),
        console=messages.append,
    )
    trainer.fit()

    assert messages[0].startswith("resume is approximate:")
    assert "PyTorch changed" in messages[0]


def test_training_without_validation_never_publishes_best_weights(
    tmp_path: Path,
) -> None:
    vocabulary = Vocabulary()
    splits = make_splits()
    training_only = GameSplits(train=splits.train, validation=(), test=())
    config = TrainingConfig(epochs=1, batch_size=2, log_every_updates=3)
    random.seed(config.seed)
    torch.manual_seed(config.seed)
    trainer = Trainer(
        model=ChessLM(tiny_spec(vocabulary)),
        vocabulary=vocabulary,
        train_dataset=ChessDataset(training_only.train, vocabulary),
        validation_dataset=ChessDataset((), vocabulary),
        config=config,
        schedule=LinearWarmupDecay(1e-3, warmup_updates=0, total_updates=3),
        data_fingerprint=split_fingerprint(training_only),
        run_directory=tmp_path / "training-only",
        device=torch.device("cpu"),
        console=lambda _: None,
    )

    trainer.fit()

    assert not (tmp_path / "training-only" / "best.weights.pt").exists()
