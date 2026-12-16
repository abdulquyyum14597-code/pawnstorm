#!/usr/bin/env python3
"""Verify that ChessLM runs forward and backward on MPS."""

import json
import random
from time import perf_counter

import torch
from torch.nn import functional as F

from pawnstorm.model import ChessLM, ModelSpec
from pawnstorm.vocabulary import Vocabulary

_SEED = 42


def main() -> None:
    if not torch.backends.mps.is_available():
        raise RuntimeError("MPS is not available")

    device = torch.device("mps")
    vocabulary = Vocabulary()
    spec = ModelSpec(vocabulary_size=len(vocabulary))
    print(json.dumps(spec.model_dump(), indent=2, sort_keys=True))
    print(f"seed: {_SEED}")

    random.seed(_SEED)
    torch.manual_seed(_SEED)

    model = ChessLM(spec).to(device)
    print(f"device: {device}")
    print(f"parameters: {model.parameter_count:,}")

    sequences = [
        ["<bos>", "e2e4", "e7e5", "g1f3", "b8c6"],
        ["<bos>", "d2d4", "d7d5", "c2c4", "e7e6"],
    ]
    token_ids = torch.tensor(
        [vocabulary.encode(sequence) for sequence in sequences],
        dtype=torch.long,
        device=device,
    )
    input_ids = token_ids[:, :-1]
    target_ids = token_ids[:, 1:]

    torch.mps.synchronize()
    started_at = perf_counter()
    logits = model(input_ids)
    loss: torch.Tensor = F.cross_entropy(logits.flatten(0, 1), target_ids.flatten())
    torch.autograd.backward(loss)
    torch.mps.synchronize()
    elapsed_seconds = perf_counter() - started_at

    if not torch.isfinite(logits).all().item() or not torch.isfinite(loss).item():
        raise RuntimeError("model produced non-finite values")
    if model.token_embedding.weight.grad is None:
        raise RuntimeError("backward pass did not reach the token embedding")

    predicted_ids = logits[:, -1].argmax(dim=-1).tolist()
    predicted_tokens = vocabulary.decode(predicted_ids)

    print(f"input_shape: {tuple(input_ids.shape)}")
    print(f"logits_shape: {tuple(logits.shape)}")
    for example, (token_id, token) in enumerate(
        zip(predicted_ids, predicted_tokens, strict=True), start=1
    ):
        print(f"prediction_{example}: id={token_id} token={token}")
    print(f"loss: {loss.item():.6f}")
    print(f"elapsed_seconds: {elapsed_seconds:.6f}")


if __name__ == "__main__":
    main()
