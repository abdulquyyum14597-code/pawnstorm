# Chess LM

A toy project to build a small language model in PyTorch and train it to predict the next Chess move.

![ChessLM match harness](./docs/demo-tui.png)

## Why?

I was reading Sebastian Raschka’s excellent book [Build a Large Language Model
(From Scratch)](https://sebastianraschka.com/llms-from-scratch/), and since I
had recently started learning chess again, I thought: why not use a Transformer
to play chess?

Of course, this was done by other people a bazillion times but this is for my own learning so I don't care
¯_(ツ)_/¯

## How it works

Our model will be fed a chess game as a token sequence of UCI moves as the input, like this:

```text
<bos> e2e4 e7e5 g1f3 b8c6 ... <white_win> <eos>
```

Given all preceding moves, the model should predict the next token as usual. 

Since each token represents a movement in this case, we can then use the output to build a chess player agent.

The model receives no explicit board representation and initially receives no legal-move mask. 

## Initial design decisions

- **Framework:** PyTorch, as used in the LLM book.
- **Hardware:** My MBA's Apple M4 with 16 GB unified memory, using MPS. 
- **Data:** Lichess standard rated games from an official monthly PGN archive.
- **Initial filters:** rapid/classical games with both players rated 1600 or higher.
- **Parsing:** Use `python-chess` used for PGN parsing, board rules, SAN-to-UCI conversion, and evaluation.
- **Tokens:** one complete UCI move per token.
- **Special tokens:** `<pad>`, `<bos>`, `<eos>`, `<white_win>`, `<black_win>`, and `<draw>`.
- **Context:** up to 256 plies, beginning from the standard initial position.
- **First model:** roughly 4–6 million parameters.

## First results

Did it work? Kinda.

The initial tries the models learned to play plausible games, but still lost pretty
consistently to weak Stockfish. 

As we already know I guess, the solution with Transformers is usually to throw more data into
GPUs and then you get better results.

For now, I've landed on using 250k games from players with elo 1800+ with a basic transformer
architecture with 5.4M parameters.

Validation loss improved from 5.17 to 2.43, and the final model eventually
checkmated Stockfish 18 at Skill Level 0 as Black in 26 plies.

<img
  src="./docs/model-vs-stockfish-checkmate.gif"
  alt="ChessLM checkmating Stockfish"
  width="420"
/>

The trained weights are available on [Hugging Face](https://huggingface.co/fsmiamoto/chess-lm).

## Match harness

The repository includes a small harness and TUI to watch ChessLM play Stockfish.

Requires Stockfish to be available on `PATH`, then place a portable `*.weights.pt` file anywhere under `data/` and run:

```sh
just harness
```

## Next steps

Given this model will learn from human matches, there's no guarantees that it
will make optimal moves like a regular chess engine. 

But in someways, that's also a charm since we can try to mimic what human players would do, which includes
random mistakes here and there.

Also the goal is not to build a good chess playing model but to learn about LLMs so whatever.

Further experimentation can be done, here's some ideas I'll leave for myself:

- Feed the board state to the model instead of just the movements.
- Use a regular LLM that can have reasoning tokens before making the movement (like a human would?)
- Unmasked versus legal-move-masked generation
- Different model sizes, context lengths, and data scales
- Have tokens at a square level (e.g `e2`) instead of movement level (`e2e4`)

## Development setup

This project uses [uv](https://docs.astral.sh/uv/) for its Python environment and a `Justfile` for common operations:

```sh
uv sync
just check
just build
just test
just smoke
```


## Data source

Lichess publishes monthly PGN archives under CC0 so it was used as the main training source.

- <https://database.lichess.org/>
