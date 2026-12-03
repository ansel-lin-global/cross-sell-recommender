# Task runner — run `just --list` to see all recipes.

default:
    @just --list

sync:
    uv sync

lint:
    uv run ruff check .

fmt:
    uv run ruff format .

fmt-check:
    uv run ruff format --check .

test:
    uv run pytest

# Full pre-push gate
check: lint fmt-check test

hooks:
    uv run pre-commit install

# End-to-end run on the synthetic world
[positional-arguments]
demo *args:
    uv run python -m cross_sell.demo "$@"

# Offline variant sweep behind ADR 004 (about a minute)
backtest:
    uv run python scripts/backtest.py
