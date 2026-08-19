.DEFAULT_GOAL := help
.PHONY: help install fmt lint types test cov check ingest index extract canonicalize graph fixture eval verify-handoff clean-cache all

help:  ## Show this help
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-18s\033[0m %s\n", $$1, $$2}'

install:  ## Create the venv and install all dependencies
	uv sync

fmt:  ## Auto-fix lint and formatting
	uv run ruff check --fix .
	uv run ruff format .

lint:  ## Lint without fixing
	uv run ruff check .

types:  ## Type-check (strict on veritas/contracts)
	uv run mypy

test:  ## Run the test suite
	uv run pytest

cov:  ## Run tests with coverage
	uv run pytest --cov=veritas --cov-report=term-missing

check: lint types test  ## Lint, type-check, and test

## --- pipeline ---------------------------------------------------------------

ingest:  ## M2: load the corpus into SQLite
	uv run veritas ingest

index:  ## M2/M3: chunk, embed, and build the indexes
	uv run veritas index

extract:  ## M4: extract atomic claims with grounded spans
	uv run veritas extract

canonicalize:  ## M5: cluster raw claims into ClaimNodes
	uv run veritas canonicalize

graph:  ## M5: emit artifacts/graph.v1.json
	uv run veritas build-graph

eval:  ## M3/M6: run the evaluation harness
	uv run veritas eval

all: ingest index extract canonicalize graph fixture eval  ## Run the whole pipeline end to end

## --- handoff ----------------------------------------------------------------

fixture:  ## Write the 50-node Phase 2 development fixture
	uv run veritas fixture

verify-handoff:  ## Validate every handoff invariant. Phase 2 runs this first.
	uv run pytest -m contract -q
	uv run veritas verify

clean-cache:  ## Drop the LLM disk cache (forces real API calls on the next run)
	rm -rf .cache/llm

# --- Phase 2 ---------------------------------------------------------------
# These consume artifacts/graph.v1.json read-only. None of them writes Phase 1
# state, and every target below runs without an API key.

candidates:  ## P2-M1: generate edge candidates, report the reduction factor
	uv run veritas2 candidates

blocking-eval:  ## P2-M1: blocking recall vs exhaustive NLI oracle (slow, ~1GB resident)
	uv run veritas2 blocking-eval --subgraph-size 200

typology-eval:  ## P2-M3: contradiction typology + downgrade rate
	uv run veritas2 typology-eval

credibility:  ## P2-M4: source scores, feature breakdown, independence report
	uv run veritas2 credibility

serve:  ## P2-M9: claim-graph viewer at http://127.0.0.1:8000 (needs `uv sync --extra api`)
	uv run uvicorn --factory veritas.phase2.api:create_app --port 8000

phase2: candidates typology-eval credibility  ## Every Phase 2 target that needs no API key
