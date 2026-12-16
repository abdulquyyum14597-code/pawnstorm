import runpy
import subprocess
import sys
from pathlib import Path


def test_absent_training_options_remain_none_for_resume_conflict_detection(
    tmp_path: Path,
) -> None:
    archive = tmp_path / "games.pgn.zst"
    archive.touch()

    parse_args = runpy.run_path("scripts/train.py")["parse_args"]
    args = parse_args(
        [str(archive), "--run-dir", str(tmp_path / "run"), "--accepted-games", "1"]
    )

    assert args.epochs is None
    assert args.batch_size is None
    assert args.weight_decay is None
    assert args.max_gradient_norm is None
    assert args.seed is None
    assert args.log_every_updates is None
    assert args.peak_learning_rate is None
    assert args.warmup_updates is None


def test_train_cli_help_exposes_fresh_and_resume_composition_surface() -> None:
    repository = Path(__file__).parents[1]

    completed = subprocess.run(
        [sys.executable, "scripts/train.py", "--help"],
        cwd=repository,
        check=False,
        capture_output=True,
        text=True,
    )

    assert completed.returncode == 0
    assert "--accepted-games" in completed.stdout
    assert "--run-dir" in completed.stdout
    assert "--device" in completed.stdout
    assert "--resume" in completed.stdout
    assert "--peak-learning-rate" in completed.stdout
