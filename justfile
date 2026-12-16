set shell := ["bash", "-eu", "-o", "pipefail", "-c"]
set positional-arguments := true

default: check

setup:
    uv sync --all-packages

test:
    uv run pytest tests
    uv run --package pawnstorm-harness pytest harness/tests

lint:
    uv run ruff check .

typecheck:
    uv run mypy src scripts
    uv run --package pawnstorm-harness mypy src harness/src harness/tests

format:
    uv run ruff format .

format-check:
    uv run ruff format --check .

check: lint format-check typecheck test

build:
    uv build

smoke:
    uv run python scripts/smoke_model.py

harness *args:
    uv run --package pawnstorm-harness pawnstorm-harness --data-dir data "$@"
