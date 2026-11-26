import functools
import json
import time
from collections.abc import Callable, Generator
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any, TypeVar

from agentic_profiler.redactor import hash_payload
from agentic_profiler.schemas import (
    AgentRun,
    ClientMetrics,
    ExecutionStatus,
    SpanType,
    TraceSpan,
    utc_now,
)
from agentic_profiler.storage import SQLiteTraceStore

F = TypeVar("F", bound=Callable[..., Any])

# context variable tracking the active profiler session across nested calls
_active_session: ContextVar["ProfilerSession | None"] = ContextVar("_active_session", default=None)


def get_active_session() -> "ProfilerSession | None":
    return _active_session.get()


class ProfilerSession:
    # manages lifecycle and span recording for a single agent run

    def __init__(
        self,
        store: SQLiteTraceStore,
        agent_name: str,
        task_id: str,
        task_input: str = "",
        agent_version: str = "0.1.0",
        config_snapshot: dict[str, Any] | None = None,
        context_limit: int | None = None,
    ) -> None:
        self.store = store
        self.context_limit = context_limit
        self._step_counter = 0
        self._span_stack: list[str] = []
        self.run = AgentRun(
            agent_name=agent_name,
            agent_version=agent_version,
            task_id=task_id,
            task_hash=hash_payload(task_input or task_id) or task_id,
            config_snapshot=config_snapshot or {},
        )

    def _next_step(self) -> int:
        step = self._step_counter
        self._step_counter += 1
        return step

    @property
    def current_parent_id(self) -> str | None:
        return self._span_stack[-1] if self._span_stack else None

    @contextmanager
    def start(self) -> Generator["ProfilerSession", None, None]:
        # activate session context and persist initial and final run state
        self.store.save_run(self.run)
        token = _active_session.set(self)
        try:
            yield self
            if self.run.status == ExecutionStatus.RUNNING:
                self.run.status = ExecutionStatus.SUCCESS
        except Exception:
            self.run.status = ExecutionStatus.FAILED
            raise
        finally:
            self.run.ended_at = utc_now()
            self.store.save_run(self.run)
            _active_session.reset(token)

    def record_span(
        self,
        span_type: SpanType,
        name: str,
        latency_ms: float,
        status: ExecutionStatus = ExecutionStatus.SUCCESS,
        provider: str | None = None,
        error_type: str | None = None,
        raw_input: str | None = None,
        raw_output: str | None = None,
        input_tokens: int = 0,
        output_tokens: int = 0,
        cached_tokens: int = 0,
        total_tokens: int | None = None,
        ttft_ms: float | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> TraceSpan:
        computed_total = total_tokens if total_tokens is not None else (input_tokens + output_tokens)
        ctx_pct = None
        if self.context_limit and self.context_limit > 0 and input_tokens > 0:
            ctx_pct = round((input_tokens / self.context_limit) * 100.0, 2)

        span = TraceSpan(
            run_id=self.run.run_id,
            parent_span_id=self.current_parent_id,
            step_index=self._next_step(),
            span_type=span_type,
            name=name,
            provider=provider,
            status=status,
            error_type=error_type,
            ended_at=utc_now(),
            input_hash=hash_payload(raw_input),
            redacted_input=raw_input,
            redacted_output=raw_output,
            client_metrics=ClientMetrics(
                latency_ms=round(latency_ms, 2),
                ttft_ms=round(ttft_ms, 2) if ttft_ms is not None else None,
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                cached_tokens=cached_tokens,
                total_tokens=computed_total,
                context_limit=self.context_limit,
                context_utilization_pct=ctx_pct,
            ),
            metadata=metadata or {},
        )
        self.store.save_span(span)
        return span


def profile_tool(name: str | None = None) -> Callable[[F], F]:
    # decorator that records tool latency, arguments hash, and exceptions into the active session

    def decorator(func: F) -> F:
        tool_name = name or func.__name__

        @functools.wraps(func)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            session = get_active_session()
            if session is None:
                return func(*args, **kwargs)

            raw_in = json.dumps({"args": [str(a) for a in args], "kwargs": {k: str(v) for k, v in kwargs.items()}})
            t0 = time.perf_counter()
            try:
                result = func(*args, **kwargs)
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                session.record_span(
                    span_type=SpanType.TOOL_CALL,
                    name=tool_name,
                    latency_ms=elapsed_ms,
                    status=ExecutionStatus.SUCCESS,
                    raw_input=raw_in,
                    raw_output=str(result),
                )
                return result
            except Exception as exc:
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                session.record_span(
                    span_type=SpanType.TOOL_CALL,
                    name=tool_name,
                    latency_ms=elapsed_ms,
                    status=ExecutionStatus.FAILED,
                    error_type=type(exc).__name__,
                    raw_input=raw_in,
                    raw_output=str(exc),
                )
                raise

        return wrapper  # type: ignore[return-value]

    return decorator


class ProfiledChatCompletions:
    # lightweight proxy around client.chat.completions to capture llm metrics

    def __init__(self, completions_api: Any, provider: str) -> None:
        self._completions = completions_api
        self._provider = provider

    def create(self, *args: Any, **kwargs: Any) -> Any:
        session = get_active_session()
        if session is None:
            return self._completions.create(*args, **kwargs)

        model = str(kwargs.get("model", "unknown"))
        messages = kwargs.get("messages", [])
        raw_in = json.dumps(messages, default=str)

        t0 = time.perf_counter()
        try:
            response = self._completions.create(*args, **kwargs)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0

            usage = getattr(response, "usage", None)
            in_tok = getattr(usage, "prompt_tokens", 0) or 0
            out_tok = getattr(usage, "completion_tokens", 0) or 0
            tot_tok = getattr(usage, "total_tokens", in_tok + out_tok) or (in_tok + out_tok)

            raw_out = None
            choices = getattr(response, "choices", None)
            if choices:
                msg = getattr(choices[0], "message", None)
                raw_out = getattr(msg, "content", None)

            session.record_span(
                span_type=SpanType.LLM_CALL,
                name=model,
                provider=self._provider,
                latency_ms=elapsed_ms,
                status=ExecutionStatus.SUCCESS,
                raw_input=raw_in,
                raw_output=raw_out,
                input_tokens=in_tok,
                output_tokens=out_tok,
                total_tokens=tot_tok,
            )
            return response
        except Exception as exc:
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            session.record_span(
                span_type=SpanType.LLM_CALL,
                name=model,
                provider=self._provider,
                latency_ms=elapsed_ms,
                status=ExecutionStatus.FAILED,
                error_type=type(exc).__name__,
                raw_input=raw_in,
            )
            raise


class ProfiledOpenAIClient:
    # drop-in wrapper for openai-compatible clients (nebius, vllm, ollama, openai)

    def __init__(self, client: Any, provider: str = "openai-compatible") -> None:
        self._client = client
        self.chat = type("ChatProxy", (), {"completions": ProfiledChatCompletions(client.chat.completions, provider)})()

    def __getattr__(self, item: str) -> Any:
        return getattr(self._client, item)


def wrap_openai_client(client: Any, provider: str = "openai-compatible") -> ProfiledOpenAIClient:
    return ProfiledOpenAIClient(client=client, provider=provider)