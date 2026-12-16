"""Durable JSONL event-stream mechanics."""

import json
import os
from hashlib import sha256
from pathlib import Path
from typing import BinaryIO, Self, cast

from pawnstorm.checkpoint.training.state import MetricsState as MetricsState


class MetricsError(ValueError):
    """The in-place metrics stream cannot safely continue."""


class MetricsLog:
    """Append JSONL events and establish checkpointed durable prefixes."""

    def __init__(self, path: Path, run_id: str, file: BinaryIO) -> None:
        self.path = path
        self.run_id = run_id
        self._file = file

    @classmethod
    def create(cls, path: str | Path, run_id: str) -> Self:
        """Create a new exclusive event stream."""

        if not run_id:
            raise ValueError("run_id must not be empty")
        metrics_path = Path(path)
        metrics_path.parent.mkdir(parents=True, exist_ok=True)
        file = cast(BinaryIO, metrics_path.open("x+b"))
        return cls(metrics_path, run_id, file)

    @classmethod
    def resume(cls, path: str | Path, state: MetricsState) -> Self:
        """Verify and truncate an existing stream to its durable prefix."""

        metrics_path = Path(path)
        if not metrics_path.is_file():
            raise MetricsError(f"metrics log does not exist: {metrics_path}")
        file = cast(BinaryIO, metrics_path.open("r+b"))
        try:
            file.seek(0, os.SEEK_END)
            size = file.tell()
            if size < state.durable_offset:
                raise MetricsError(
                    "metrics log is shorter than its checkpointed durable prefix"
                )
            actual_sha256 = _prefix_sha256(file, state.durable_offset)
            if actual_sha256 != state.prefix_sha256:
                raise MetricsError("metrics durable prefix SHA-256 does not match")
            file.truncate(state.durable_offset)
            file.flush()
            os.fsync(file.fileno())
            file.seek(0, os.SEEK_END)
        except BaseException:
            file.close()
            raise
        return cls(metrics_path, state.run_id, file)

    def append(self, event: dict[str, object]) -> None:
        """Append one canonical JSON event without making it durable yet."""

        encoded = (
            json.dumps(
                event,
                allow_nan=False,
                separators=(",", ":"),
                sort_keys=True,
            )
            + "\n"
        ).encode("utf-8")
        self._file.write(encoded)

    def make_durable(self) -> MetricsState:
        """Flush and fsync all events, returning their exact prefix identity."""

        self._file.flush()
        os.fsync(self._file.fileno())
        offset = self._file.tell()
        return MetricsState(
            run_id=self.run_id,
            durable_offset=offset,
            prefix_sha256=_prefix_sha256(self._file, offset),
        )

    def close(self) -> None:
        """Close the stream; only ``make_durable`` establishes a checkpoint prefix."""

        self._file.close()


def _prefix_sha256(file: BinaryIO, offset: int) -> str:
    digest = sha256()
    file.seek(0)
    remaining = offset
    while remaining:
        chunk = file.read(min(remaining, 1024 * 1024))
        if not chunk:
            raise MetricsError("metrics log ended inside its durable prefix")
        digest.update(chunk)
        remaining -= len(chunk)
    file.seek(0, os.SEEK_END)
    return digest.hexdigest()
