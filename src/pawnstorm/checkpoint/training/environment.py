"""Diagnostic runtime identity for training continuation."""

import platform

import torch

from pawnstorm.checkpoint.training.state import EnvironmentMetadata


def current_environment(
    device: torch.device, source_revision: str = "unknown"
) -> EnvironmentMetadata:
    """Describe continuation-relevant runtime versions without enforcing them."""

    return EnvironmentMetadata(
        python_version=platform.python_version(),
        torch_version=str(torch.__version__),
        device_type=device.type,
        source_revision=source_revision,
    )
