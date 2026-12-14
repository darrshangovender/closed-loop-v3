# Developer shortcuts. Run `make check` before sending a change.
# Set PYTHON to pick an interpreter, e.g. `make PYTHON=.venv/bin/python check`.
PYTHON ?= python

.PHONY: install test test-all lint format typecheck check bench-check

install:  ## install this package (it pulls in closed-loop v0.2 and v0.1 by tag) with its dev tools
	$(PYTHON) -m pip install -e ".[dev]"

test:  ## the fast tests; "slow" ones run the pipeline (tens of seconds in all) and "data" ones need the C-MAPSS files
	$(PYTHON) -m pytest tests/ -q -m "not slow"

test-all:  ## everything; tests marked "data" are skipped when the C-MAPSS files are not there
	$(PYTHON) -m pytest tests/ -q

lint:
	$(PYTHON) -m ruff check .
	$(PYTHON) -m ruff format --check .

format:
	$(PYTHON) -m ruff format .

typecheck:
	$(PYTHON) -m mypy

bench-check:  ## needs no data: the ledger, the hashes, the anchors, the published documents
	$(PYTHON) benchmarks/run.py --check

check: lint typecheck test-all bench-check
