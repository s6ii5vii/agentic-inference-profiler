from agentic_profiler.analytics import analyze_run
from agentic_profiler.schemas import (
    AgentRun,
    ClientMetrics,
    ExecutionStatus,
    SpanType,
    TraceSpan,
)
from agentic_profiler.storage import SQLiteTraceStore


def test_sqlite_roundtrip_and_redaction(tmp_path) -> None:
    db_file = tmp_path / "test_traces.db"
    store = SQLiteTraceStore(db_path=db_file, store_payloads=True)

    run = AgentRun(
        agent_name="coding-agent",
        task_id="fix-bug-01",
        task_hash="abc123",
    )
    store.save_run(run)

    span = TraceSpan(
        run_id=run.run_id,
        step_index=0,
        span_type=SpanType.LLM_CALL,
        name="nvidia/Nemotron-3_5-Lightning",
        provider="nebius",
        redacted_input="Authorization: Bearer super_secret_token_12345 and sk-abcdefghijklmnop1234",
        client_metrics=ClientMetrics(latency_ms=1200.0, input_tokens=400, output_tokens=100, total_tokens=500),
    )
    store.save_span(span)

    loaded_run = store.get_run(run.run_id)
    loaded_spans = store.get_spans(run.run_id)
    store.close()

    assert loaded_run is not None
    assert loaded_run.agent_name == "coding-agent"
    assert len(loaded_spans) == 1
    assert "super_secret_token_12345" not in (loaded_spans[0].redacted_input or "")
    assert "sk-abcdefghijklmnop1234" not in (loaded_spans[0].redacted_input or "")
    assert "[REDACTED]" in (loaded_spans[0].redacted_input or "")


def test_bottleneck_detection_flags_duplicates_retries_and_growth() -> None:
    run = AgentRun(
        agent_name="coding-agent",
        task_id="fix-bug-02",
        task_hash="def456",
    )

    spans = [
        TraceSpan(
            run_id=run.run_id,
            step_index=0,
            span_type=SpanType.LLM_CALL,
            name="nemotron",
            client_metrics=ClientMetrics(latency_ms=1000.0, input_tokens=1000, output_tokens=200, total_tokens=1200),
        ),
        TraceSpan(
            run_id=run.run_id,
            step_index=1,
            span_type=SpanType.TOOL_CALL,
            name="pytest",
            status=ExecutionStatus.FAILED,
            redacted_input="pytest tests/test_core.py",
            client_metrics=ClientMetrics(latency_ms=4200.0),
        ),
        TraceSpan(
            run_id=run.run_id,
            step_index=2,
            span_type=SpanType.TOOL_CALL,
            name="pytest",
            status=ExecutionStatus.FAILED,
            redacted_input="pytest tests/test_core.py",
            client_metrics=ClientMetrics(latency_ms=4100.0),
        ),
        TraceSpan(
            run_id=run.run_id,
            step_index=3,
            span_type=SpanType.LLM_CALL,
            name="nemotron",
            client_metrics=ClientMetrics(latency_ms=1500.0, input_tokens=2800, output_tokens=250, total_tokens=3050),
        ),
        TraceSpan(
            run_id=run.run_id,
            step_index=4,
            span_type=SpanType.LLM_CALL,
            name="nemotron",
            client_metrics=ClientMetrics(latency_ms=2000.0, input_tokens=4600, output_tokens=300, total_tokens=4900),
        ),
    ]

    # simulate storage hash generation
    from agentic_profiler.redactor import hash_payload

    for s in spans:
        s.input_hash = hash_payload(s.redacted_input)

    metrics = analyze_run(run, spans)
    flag_codes = {b.code for b in metrics.bottlenecks}

    assert metrics.total_llm_calls == 3
    assert metrics.total_tool_calls == 2
    assert metrics.duplicate_call_count == 1
    assert metrics.retry_count == 2
    assert metrics.prompt_growth_slope == 1800.0
    assert "DUPLICATE_OPERATIONS" in flag_codes
    assert "RETRY_THRASHING" in flag_codes
    assert "RAPID_CONTEXT_GROWTH" in flag_codes
    assert "TOOL_LATENCY_DOMINANT" in flag_codes