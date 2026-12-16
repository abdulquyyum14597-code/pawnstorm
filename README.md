# pawnstorm

A 5.4M-parameter transformer that plays chess by predicting the next move, one token per move, with no board, no search and no eval function.

![pawnstorm match harness](./docs/demo-tui.png)

## What it is

- **Model:** decoder-only transformer, about 5.4M parameters, plain PyTorch.
- **Modality:** text tokens. A game is a sequence of UCI moves, one token per move (SAN from PGN is converted to UCI). Input is the moves so far, output is the next move.
- **Vocabulary:** every UCI move plus `<pad>`, `<bos>`, `<eos>`, `<white_win>`, `<black_win>`, `<draw>`.
- **Context:** up to 256 plies from the standard start position.

```text
<bos> e2e4 e7e5 g1f3 b8c6 ... <white_win> <eos>
```

Trained on 250k Lichess games (both players 1800+), validation loss went from 5.17 to 2.43, and it has checkmated Stockfish 18 at skill level 0.

## Quickstart

Install ([uv](https://docs.astral.sh/uv/)):

```sh
uv sync --all-packages
```

Train on a Lichess archive (`.pgn.zst` from <https://database.lichess.org/>). Device is picked automatically: CUDA, then MPS, then CPU.

```sh
uv run python scripts/train.py lichess_db_standard_rated_2024-01.pgn.zst \
  --run-dir runs/first --accepted-games 250000
```

The best checkpoint is written to `runs/first/best.weights.pt`.

Play it against Stockfish in the TUI (needs `stockfish` on `PATH`):

```sh
uv run --package pawnstorm-harness pawnstorm-harness --weights runs/first/best.weights.pt
# or: just harness   (picks any *.weights.pt under data/)
```

## Inference in plain PyTorch

```python
import torch
from pawnstorm.checkpoint import load_portable_weights
from pawnstorm.vocabulary import Vocabulary

vocab = Vocabulary()
model = load_portable_weights("best.weights.pt", vocab, "cpu")  # or "cuda"

ids = torch.tensor([vocab.encode(["<bos>", "e2e4", "e7e5", "g1f3"])])
with torch.no_grad():
    logits = model(ids)[0, -1]
print(vocab.decode([int(logits.argmax())]))  # predicted next move, e.g. ['b8c6']
```

Outputs are not masked to legal moves. To play, rank the logits and take the first legal move (see `select_legal_move` in `harness/src/pawnstorm_harness/players/pawnstorm.py`).

## Deploy

The model is a small plain PyTorch module. No Triton, vLLM or llama.cpp needed: load it with `load_portable_weights` and run it on CPU or GPU inside any Python service.

Push weights to a Hugging Face model repo:

```sh
huggingface-cli login
huggingface-cli upload <user>/pawnstorm best.weights.pt
```

## Development

```sh
just check   # lint, format check, typecheck, tests
```

Credits: based on [fsmiamoto/chess-lm](https://github.com/fsmiamoto/chess-lm).
