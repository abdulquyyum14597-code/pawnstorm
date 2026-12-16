from pathlib import Path

import pytest

from pawnstorm.training import MetricsError, MetricsLog


def test_resume_verifies_durable_prefix_and_truncates_abandoned_tail(
    tmp_path: Path,
) -> None:
    path = tmp_path / "metrics.jsonl"
    metrics = MetricsLog.create(path, run_id="run-1")
    metrics.append({"event": "run", "run_id": "run-1"})
    durable = metrics.make_durable()
    expected_prefix = path.read_bytes()
    metrics.append({"event": "abandoned-window"})
    metrics.close()

    resumed = MetricsLog.resume(path, durable)

    assert path.read_bytes() == expected_prefix
    resumed.append({"event": "resume"})
    resumed.close()


def test_resume_rejects_missing_or_changed_durable_metrics(tmp_path: Path) -> None:
    path = tmp_path / "metrics.jsonl"
    metrics = MetricsLog.create(path, run_id="run-1")
    metrics.append({"event": "run", "run_id": "run-1"})
    durable = metrics.make_durable()
    metrics.close()

    changed = bytearray(path.read_bytes())
    changed[0] = ord("X")
    path.write_bytes(changed)
    with pytest.raises(MetricsError, match="prefix"):
        MetricsLog.resume(path, durable)

    path.unlink()
    with pytest.raises(MetricsError, match="does not exist"):
        MetricsLog.resume(path, durable)
