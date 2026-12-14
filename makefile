.PHONY: all install docs explore lint typecheck test test-examples ci yapf zip
all: test

install:
	uv sync --locked

PORT ?= 8000
ATLAS_PYTHON ?= $(firstword $(wildcard .venv/bin/python .venv-gpu/bin/python) python3)
explore:
	$(ATLAS_PYTHON) -m leniax.atlas outputs --index-only
	python3 -m http.server $(PORT) --bind 127.0.0.1 --directory outputs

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
