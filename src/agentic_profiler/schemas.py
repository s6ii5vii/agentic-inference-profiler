from datetime import datetime, timezone
from enum import Enum
from typing import Any
from uuid import uuid4

from pydantic import BaseModel, Field


def utc_now() -> datetime:
    # return timezone-aware utc timestamp
    return datetime.now(timezone.utc)


class SpanType(str, Enum):
    LLM_CALL = "llm_call"
    TOOL_CALL = "tool_call"
    REASONING_STEP = "reasoning_step"
    RETRY = "retry"


class ExecutionStatus(str, Enum):
    RUNNING = "running"
    SUCCESS = "success"
    FAILED = "failed"
    TIMEOUT = "timeout"


class ClientMetrics(BaseModel):
    # metrics directly observable from client sdk or api response
    latency_ms: float = 0.0
    ttft_ms: float | None = None
    input_tokens: int = 0
    output_tokens: int = 0
    cached_tokens: int = 0
    total_tokens: int = 0
    context_limit: int | None = None
    context_utilization_pct: float | None = None


class RuntimeMetrics(BaseModel):
    # hardware and serving engine metrics (populated when local runtime telemetry is available)
    queue_wait_ms: float | None = None
    kv_cache_usage_pct: float | None = None
    batch_size: int | None = None
    gpu_mem_mb: float | None = None
    gpu_util_pct: float | None = None


class TraceSpan(BaseModel):
    span_id: str = Field(default_factory=lambda: str(uuid4()))
    run_id: str
    parent_span_id: str | None = None
    step_index: int
    span_type: SpanType
    name: str
    provider: str | None = None
    status: ExecutionStatus = ExecutionStatus.SUCCESS
    error_type: str | None = None
    started_at: datetime = Field(default_factory=utc_now)
    ended_at: datetime | None = None
    input_hash: str | None = None
    redacted_input: str | None = None
    redacted_output: str | None = None
    client_metrics: ClientMetrics = Field(default_factory=ClientMetrics)
    runtime_metrics: RuntimeMetrics = Field(default_factory=RuntimeMetrics)
    metadata: dict[str, Any] = Field(default_factory=dict)


class AgentRun(BaseModel):
    run_id: str = Field(default_factory=lambda: str(uuid4()))
    agent_name: str
    agent_version: str = "0.1.0"
    task_id: str
    task_hash: str
    config_snapshot: dict[str, Any] = Field(default_factory=dict)
    status: ExecutionStatus = ExecutionStatus.RUNNING
    task_passed: bool | None = None
    started_at: datetime = Field(default_factory=utc_now)
    ended_at: datetime | None = None


class BottleneckSeverity(str, Enum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"


class BottleneckFlag(BaseModel):
    code: str
    severity: BottleneckSeverity
    summary: str
    evidence: dict[str, Any] = Field(default_factory=dict)


class ComputedRunMetrics(BaseModel):
    # deterministic post-run aggregations separated from llm interpretations
    run_id: str
    total_duration_ms: float
    total_llm_calls: int
    total_tool_calls: int
    retry_count: int
    duplicate_call_count: int
    total_input_tokens: int
    total_output_tokens: int
    total_tokens: int
    wasted_retry_tokens: int
    prompt_growth_slope: float
    llm_time_pct: float
    tool_time_pct: float
    bottlenecks: list[BottleneckFlag] = Field(default_factory=list)