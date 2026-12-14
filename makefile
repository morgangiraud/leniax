.PHONY: all install docs lint typecheck test test-examples ci yapf zip
all: test

install:
	uv sync --locked --extra optim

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
