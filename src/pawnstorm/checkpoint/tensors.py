"""Portable CPU snapshots of live tensor state."""

from collections.abc import Mapping
from typing import cast

import torch
from torch import nn


def synchronize_model(model: nn.Module) -> None:
    """Wait for outstanding MPS work before observing model state."""

    parameter = next(model.parameters(), None)
    if parameter is not None and parameter.device.type == "mps":
        torch.mps.synchronize()


def model_state_on_cpu(model: nn.Module) -> dict[str, torch.Tensor]:
    """Copy a model state dictionary to independent CPU tensors."""

    synchronize_model(model)
    return {
        name: tensor.detach().cpu().clone()
        for name, tensor in model.state_dict().items()
    }


def object_on_cpu(value: object) -> object:
    """Recursively snapshot tensors while preserving plain container structure."""

    if isinstance(value, torch.Tensor):
        return value.detach().cpu().clone()
    if isinstance(value, Mapping):
        return {
            key: object_on_cpu(item)
            for key, item in cast(Mapping[object, object], value).items()
        }
    if isinstance(value, list):
        return [object_on_cpu(item) for item in value]
    if isinstance(value, tuple):
        return tuple(object_on_cpu(item) for item in value)
    return value
