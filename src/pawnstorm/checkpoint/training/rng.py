"""Random-state capture and restoration for durable checkpoints."""

import random
from typing import cast

import torch

from pawnstorm.checkpoint.tensors import synchronize_model
from pawnstorm.checkpoint.training.state import PythonRandomState, RngState
from pawnstorm.model import ChessLM


def capture_rng_state(model: ChessLM) -> RngState:
    """Synchronize model work and snapshot all available random streams."""

    synchronize_model(model)
    mps_state = torch.mps.get_rng_state().cpu().clone() if _mps_available() else None
    return RngState(
        python=cast(PythonRandomState, random.getstate()),
        torch_cpu=torch.get_rng_state().cpu().clone(),
        torch_mps=mps_state,
    )


def restore_rng_state(state: RngState) -> None:
    """Restore RNG streams after all resume-time construction and repair."""

    random.setstate(state.python)
    torch.set_rng_state(state.torch_cpu)
    if state.torch_mps is not None and _mps_available():
        torch.mps.set_rng_state(state.torch_mps)


def _mps_available() -> bool:
    return torch.backends.mps.is_available()
