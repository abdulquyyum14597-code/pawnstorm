"""Padding-aware language-model loss."""

import torch
from torch.nn import functional as F


def token_cross_entropy(
    logits: torch.Tensor, targets: torch.Tensor, pad_id: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return summed cross-entropy and valid-token count, excluding padding."""

    if logits.ndim != 3 or targets.ndim != 2:
        raise ValueError("logits and targets must have shapes (B, T, V) and (B, T)")
    if logits.shape[:2] != targets.shape:
        raise ValueError("logits and targets batch/sequence shapes must match")
    loss_sum = F.cross_entropy(
        logits.flatten(0, 1),
        targets.flatten(),
        ignore_index=pad_id,
        reduction="sum",
    )
    return loss_sum, targets.ne(pad_id).sum()
