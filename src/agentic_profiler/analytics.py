from collections import Counter

from agentic_profiler.schemas import (
    AgentRun,
    BottleneckFlag,
    BottleneckSeverity,
    ComputedRunMetrics,
    ExecutionStatus,
    SpanType,
    TraceSpan,
)


def _compute_linear_slope(values: list[int]) -> float:
    # compute ordinary least squares slope of token growth across sequential llm calls
    n = len(values)
    if n < 2:
        return 0.0
    x_mean = (n - 1) / 2.0
    y_mean = sum(values) / n
    numerator = sum((i - x_mean) * (y - y_mean) for i, y in enumerate(values))
    denominator = sum((i - x_mean) ** 2 for i in range(n))
    return round(numerator / denominator, 2) if denominator > 0 else 0.0


def analyze_run(run: AgentRun, spans: list[TraceSpan]) -> ComputedRunMetrics:
    # compute deterministic metrics and detect structural bottlenecks from recorded spans
    llm_spans = [s for s in spans if s.span_type == SpanType.LLM_CALL]
    tool_spans = [s for s in spans if s.span_type == SpanType.TOOL_CALL]

    llm_latency_ms = sum(s.client_metrics.latency_ms for s in llm_spans)
    tool_latency_ms = sum(s.client_metrics.latency_ms for s in tool_spans)
    total_span_latency_ms = sum(s.client_metrics.latency_ms for s in spans)

    if run.ended_at and run.started_at:
        wall_ms = (run.ended_at - run.started_at).total_seconds() * 1000.0
        total_duration_ms = max(wall_ms, total_span_latency_ms)
    else:
        total_duration_ms = total_span_latency_ms

    total_input_tokens = sum(s.client_metrics.input_tokens for s in llm_spans)
    total_output_tokens = sum(s.client_metrics.output_tokens for s in llm_spans)
    total_tokens = sum(
        s.client_metrics.total_tokens or (s.client_metrics.input_tokens + s.client_metrics.output_tokens)
        for s in llm_spans
    )

    # detect retries and wasted tokens from failed spans
    failed_spans = [s for s in spans if s.status in (ExecutionStatus.FAILED, ExecutionStatus.TIMEOUT)]
    explicit_retries = [s for s in spans if s.span_type == SpanType.RETRY]
    retry_count = max(len(failed_spans), len(explicit_retries))
    wasted_retry_tokens = sum(
        s.client_metrics.total_tokens or (s.client_metrics.input_tokens + s.client_metrics.output_tokens)
        for s in failed_spans
        if s.span_type == SpanType.LLM_CALL
    )

    # detect duplicate operations using (span_type, name, input_hash)
    call_signatures = [
        (s.span_type.value, s.name, s.input_hash)
        for s in spans
        if s.input_hash is not None
    ]
    sig_counts = Counter(call_signatures)
    duplicate_call_count = sum(count - 1 for count in sig_counts.values() if count > 1)

    # measure prompt growth slope across consecutive llm calls
    input_token_series = [s.client_metrics.input_tokens for s in llm_spans]
    prompt_growth_slope = _compute_linear_slope(input_token_series)

    llm_time_pct = round((llm_latency_ms / total_duration_ms) * 100.0, 2) if total_duration_ms > 0 else 0.0
    tool_time_pct = round((tool_latency_ms / total_duration_ms) * 100.0, 2) if total_duration_ms > 0 else 0.0

    bottlenecks: list[BottleneckFlag] = []

    # flag 1: duplicate operations
    if duplicate_call_count > 0:
        repeated_ops = [
            {"type": sig[0], "name": sig[1], "count": count}
            for sig, count in sig_counts.items()
            if count > 1
        ]
        bottlenecks.append(
            BottleneckFlag(
                code="DUPLICATE_OPERATIONS",
                severity=BottleneckSeverity.HIGH if duplicate_call_count >= 2 else BottleneckSeverity.MEDIUM,
                summary=f"detected {duplicate_call_count} redundant identical operation(s)",
                evidence={"repeated_operations": repeated_ops},
            )
        )

    # flag 2: retry thrashing
    if retry_count >= 2:
        bottlenecks.append(
            BottleneckFlag(
                code="RETRY_THRASHING",
                severity=BottleneckSeverity.HIGH if retry_count >= 3 else BottleneckSeverity.MEDIUM,
                summary=f"detected {retry_count} failed/retried execution steps",
                evidence={
                    "retry_count": retry_count,
                    "wasted_retry_tokens": wasted_retry_tokens,
                },
            )
        )

    # flag 3: rapid context accumulation
    if len(input_token_series) >= 3 and prompt_growth_slope >= 500.0:
        bottlenecks.append(
            BottleneckFlag(
                code="RAPID_CONTEXT_GROWTH",
                severity=BottleneckSeverity.HIGH if prompt_growth_slope >= 1500.0 else BottleneckSeverity.MEDIUM,
                summary=f"prompt size grows by ~{prompt_growth_slope:.0f} tokens per llm call",
                evidence={
                    "prompt_growth_slope": prompt_growth_slope,
                    "initial_input_tokens": input_token_series[0],
                    "final_input_tokens": input_token_series[-1],
                },
            )
        )

    # flag 4: tool-bound execution bottleneck
    if total_duration_ms > 0 and tool_time_pct >= 60.0:
        slowest_tool = max(tool_spans, key=lambda s: s.client_metrics.latency_ms)
        bottlenecks.append(
            BottleneckFlag(
                code="TOOL_LATENCY_DOMINANT",
                severity=BottleneckSeverity.MEDIUM,
                summary=f"tool execution accounts for {tool_time_pct:.1f}% of total runtime",
                evidence={
                    "tool_time_pct": tool_time_pct,
                    "slowest_tool": slowest_tool.name,
                    "slowest_tool_ms": slowest_tool.client_metrics.latency_ms,
                },
            )
        )

    return ComputedRunMetrics(
        run_id=run.run_id,
        total_duration_ms=round(total_duration_ms, 2),
        total_llm_calls=len(llm_spans),
        total_tool_calls=len(tool_spans),
        retry_count=retry_count,
        duplicate_call_count=duplicate_call_count,
        total_input_tokens=total_input_tokens,
        total_output_tokens=total_output_tokens,
        total_tokens=total_tokens,
        wasted_retry_tokens=wasted_retry_tokens,
        prompt_growth_slope=prompt_growth_slope,
        llm_time_pct=llm_time_pct,
        tool_time_pct=tool_time_pct,
        bottlenecks=bottlenecks,
    )