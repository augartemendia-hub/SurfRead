.PHONY: check lint format typecheck test fixture sample docs

check: lint typecheck test

lint:
	uv run ruff check .
	uv run ruff format --check .

format:
	uv run ruff check --fix .
	uv run ruff format .

typecheck:
	uv run mypy

test:
	uv run pytest

fixture:
	uv run python scripts/make_fixture.py

sample: fixture
	uv run surfread analyze tests/fixtures/sample.mp4 --out out/sample --detector blob

docs:
	uv run python scripts/build_docs.py
