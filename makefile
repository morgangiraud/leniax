.PHONY: all install demo discover clean-outputs docs explore lint typecheck test test-examples ci yapf zip
all: test

install:
	uv sync --locked --python 3.12

DEVICE ?= cpu
ALGORITHM ?= both
PRESET ?= base
BUDGET ?= 256
SEED ?= 1
demo:
	bash scripts/search.sh "$(DEVICE)" both base algo.budget=8 algo.batch_size=4 run_params.seed=2

discover:
	bash scripts/search.sh "$(DEVICE)" "$(ALGORITHM)" "$(PRESET)" algo.budget=$(BUDGET) run_params.seed=$(SEED)

clean-outputs:
	@set -eu; mkdir -p tmp; \
	if [ -d outputs ]; then backup=$$(mktemp -d tmp/previous-runs.XXXXXXXX); \
	    mv outputs "$$backup/"; echo "Saved previous results in $$backup/outputs"; fi; \
	mkdir -p outputs

PORT ?= 8000
RUNS ?= outputs
ALL ?= 0
ATLAS_PYTHON ?= $(firstword $(wildcard .venv/bin/python .venv-gpu/bin/python) python3)
explore:
	$(ATLAS_PYTHON) -m leniax.atlas "$(RUNS)" $(if $(filter 1,$(ALL)),--all)
	@echo "Open http://127.0.0.1:$(PORT)/ in a browser. Press Ctrl+C to stop."
	$(ATLAS_PYTHON) -m http.server $(PORT) --bind 127.0.0.1 --directory "$(RUNS)"

docs:
	$(MAKE) -C docs clean
	$(MAKE) -C docs html

yapf:
	yapf --style tox.ini -r -i leniax tests examples scripts tools benchmarks

lint:
	ruff check leniax tests examples scripts tools benchmarks

typecheck:
	mypy leniax examples scripts

test:
	python -m pytest tests

test-examples:
	bash tests/examples.sh

ci: lint typecheck test test-examples

zip:
	uv build --sdist
