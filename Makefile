.DEFAULT_GOAL := install
.PHONY: install fmt lint typecheck test test-slow test-postgres docs examples wheel-smoke check

# `make test TESTS=tests/test_x.py::test_y` runs only that, slow or not.
TESTS ?=
PYTEST_ARGS ?=
WORKERS ?= auto
PYTEST = uv run --extra demo pytest -q $(PYTEST_ARGS)

install:
	uv sync --group dev --extra demo
	uv run --no-sync prek install -t pre-commit -t pre-push

fmt:
	uv run ruff format .
	uv run ruff check --fix .

lint:
	uv run ruff format --check .
	uv run ruff check .
	uv run tach check
	uv run --project "$(CURDIR)" --directory packages/metric-definitions tach check
	uv run vulture
	uv run python scripts/audit_verbosity.py

typecheck:
	uv run --extra demo ty check

test:
ifneq ($(TESTS),)
	$(PYTEST) -m "" $(if $(findstring ::,$(TESTS)),,-n $(WORKERS)) $(TESTS)
else
	$(PYTEST) -n $(WORKERS)
endif

test-slow:
	$(PYTEST) -n $(WORKERS) -m slow

# The tests that open a warehouse, with PostgreSQL in the place of DuckDB.
test-postgres:
	@test -n "$(INCR_TEST_POSTGRES)" || { echo 'usage: make test-postgres INCR_TEST_POSTGRES=postgresql://user@localhost/database'; exit 2; }
	INCR_TEST_POSTGRES="$(INCR_TEST_POSTGRES)" uv run --extra demo --group warehouse-backends \
		pytest -q $(PYTEST_ARGS) -n $(WORKERS) -m integration $$(grep -l warehouse_support tests/test_*.py)

docs examples:
	uv run nox -s $@

wheel-smoke:
	uv build --clear
	uv run nox -s wheel_smoke wheel_smoke_demo

check: lint typecheck test
