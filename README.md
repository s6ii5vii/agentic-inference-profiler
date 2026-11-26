# agentic-inference-profiler

Performance engineering and workload optimization platform for autonomous AI agents.

## overview

Autonomous AI agents execute multi-step workflows involving repeated LLM calls, tool invocations, retries, and accumulating context windows. `agentic-inference-profiler` instruments agent runs, records normalized execution spans, detects structural bottlenecks deterministically, and validates whether proposed optimizations improve efficiency without degrading task correctness.

## current capabilities (stage 1)

- **framework-agnostic instrumentation (`tracing.py`)**: `ProfilerSession` context manager, `@profile_tool` decorator, and `wrap_openai_client()` proxy for OpenAI-compatible endpoints (Nebius Token Factory, vLLM, Ollama, OpenAI).
- **secret redaction (`redactor.py`)**: pre-storage regex scrubbing for API keys, bearer tokens, and environment secrets alongside SHA-256 payload hashing for duplicate detection.
- **local trace persistence (`storage.py`)**: SQLite trace store with WAL mode separating client-observed telemetry (latency, TTFT, token usage, context utilization) from runtime-observed metrics.
- **deterministic bottleneck engine (`analytics.py`)**: rule-based detection of redundant tool/LLM calls, retry thrashing, linear prompt-growth slope, and tool-dominant latency bottlenecks.

## project structure

```text
src/agentic_profiler/
├── schemas.py      # typed run, span, telemetry, and bottleneck models
├── redactor.py     # pre-persistence secret scrubber and sha-256 payload hasher
├── storage.py      # sqlite trace store (wal mode)
├── tracing.py      # session context manager, tool decorator, and llm client wrapper
└── analytics.py    # deterministic metrics and bottleneck detection
examples/
└── simulate.py     # offline multi-step coding agent simulation
scripts/
└── smoke_nebius.py # live nebius token factory + langsmith connectivity check
tests/
├── test_analytics.py
└── test_tracing.py

```

## quickstart

```bash
python -m venv .venv
source .venv/bin/activate  # windows: .venv\Scripts\activate
pip install -e ".[dev]"

```

Run the offline test suite and demo simulation:

```bash
pytest
python examples/simulate.py

```

## roadmap

1. **stage 1 — profiling & observability (in progress)**: trace ingestion, deterministic bottleneck detection, controlled A/B experiment validation, and Nemotron root-cause diagnostics.
2. **stage 2 — workload intelligence**: historical trace datasets, token/latency prediction models, and anomaly detection.
3. **stage 3 — agent-aware inference optimization**: dynamic model routing, adaptive batching, and hardware-aware scheduling.

## license

MIT
