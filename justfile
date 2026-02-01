set dotenv-load := true

# Default recipe
default:
    @just run estimate-vram --help

init:
    uv run pre-commit install

run *args:
    uv run {{args}}

lint:
    uv run ruff check --fix --unsafe-fixes
    uv run ruff format
