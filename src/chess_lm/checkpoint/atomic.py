"""Durable atomic writes for PyTorch artifacts."""

import os
import tempfile
from pathlib import Path

import torch


def atomic_torch_save(payload: dict[str, object], target: str | Path) -> None:
    """Durably replace ``target`` with a standard ``torch.save`` payload."""

    target_path = Path(target)
    target_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path: Path | None = None

    try:
        with tempfile.NamedTemporaryFile(
            mode="w+b",
            prefix=f".{target_path.name}.",
            suffix=".tmp",
            dir=target_path.parent,
            delete=False,
        ) as temporary:
            temporary_path = Path(temporary.name)
            torch.save(payload, temporary)
            temporary.flush()
            os.fsync(temporary.fileno())

        os.replace(temporary_path, target_path)
        temporary_path = None
        directory_descriptor = os.open(target_path.parent, os.O_RDONLY)
        try:
            os.fsync(directory_descriptor)
        finally:
            os.close(directory_descriptor)
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)
