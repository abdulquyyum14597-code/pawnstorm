import os
from pathlib import Path

from pawnstorm_harness.weights import discover_weights


def test_discovery_filters_and_sorts_without_loading(tmp_path: Path) -> None:
    older = tmp_path / "run-a" / "best.weights.pt"
    newer = tmp_path / "nested" / "run-b" / "final.weights.pt"
    ignored = tmp_path / "run-a" / "training.checkpoint.pt"
    older.parent.mkdir()
    newer.parent.mkdir(parents=True)
    older.write_bytes(b"not actually torch")
    newer.write_bytes(b"still not torch")
    ignored.write_bytes(b"checkpoint")
    os.utime(older, (100, 100))
    os.utime(newer, (200, 200))

    artifacts = discover_weights(tmp_path)

    assert [artifact.relative_path for artifact in artifacts] == [
        Path("nested/run-b/final.weights.pt"),
        Path("run-a/best.weights.pt"),
    ]
    assert artifacts[0].size == len(b"still not torch")
