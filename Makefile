all: run

install:
	uv sync

run:
	@uv run python -m src --functions_definition data/input/functions_definition.json

debug:
	uv run python3 -m pdb src

test:
	uv run pytest

clean:
	find . -type d -name __pycache__ -exec rm -rf {} +
	find . -type d -name .mypy_cache -exec rm -rf {} +

lint:
	flake8 src
	mypy src

lint-strict:
	flake8 src
	mypy src --strict

.PHONY: install run debug clean lint lint-strict test