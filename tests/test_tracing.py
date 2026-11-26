from types import SimpleNamespace

from agentic_profiler.analytics import analyze_run
from agentic_profiler.storage import SQLiteTraceStore
from agentic_profiler.tracing import ProfilerSession, profile_tool, wrap_openai_client


class _DummyCompletions:
    def create(self, **kwargs):
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content="patched file"))],
            usage=SimpleNamespace(prompt_tokens=600, completion_tokens=120, total_tokens=720),
        )


class _DummyClient:
    def __init__(self) -> None:
        self.chat = SimpleNamespace(completions=_DummyCompletions())


@profile_tool("read_repo_file")
def read_repo_file(path: str) -> str:
    return f"contents of {path}"


def test_session_captures_tools_and_llm_calls(tmp_path) -> None:
    store = SQLiteTraceStore(db_path=tmp_path / "sdk_test.db")
    client = wrap_openai_client(_DummyClient(), provider="nebius")

    session = ProfilerSession(
        store=store,
        agent_name="mini-coder",
        task_id="task-101",
        task_input="fix bug in auth.py",
        context_limit=8192,
    )

    with session.start():
        read_repo_file("auth.py")
        read_repo_file("auth.py")  # intentional duplicate call
        client.chat.completions.create(
            model="nvidia/Nemotron-3_5-Lightning",
            messages=[{"role": "user", "content": "fix auth.py"}],
        )

    spans = store.get_spans(session.run.run_id)
    metrics = analyze_run(store.get_run(session.run.run_id), spans)
    store.close()

    assert len(spans) == 3
    assert metrics.total_tool_calls == 2
    assert metrics.total_llm_calls == 1
    assert metrics.duplicate_call_count == 1
    assert spans[2].client_metrics.context_utilization_pct == round((600 / 8192) * 100, 2)