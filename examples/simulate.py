import time
from types import SimpleNamespace

from rich.console import Console
from rich.table import Table

from agentic_profiler.analytics import analyze_run
from agentic_profiler.storage import SQLiteTraceStore
from agentic_profiler.tracing import ProfilerSession, profile_tool, wrap_openai_client

console = Console()


class MockNebiusCompletions:
    # simulates growing prompt context across agent reasoning iterations
    def __init__(self) -> None:
        self.turn = 0

    def create(self, **kwargs):
        self.turn += 1
        time.sleep(0.05)
        prompt_tokens = 1200 + (self.turn * 1900)
        completion_tokens = 240
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=f"step {self.turn} patch proposal"))],
            usage=SimpleNamespace(
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                total_tokens=prompt_tokens + completion_tokens,
            ),
        )


class MockNebiusClient:
    def __init__(self) -> None:
        self.chat = SimpleNamespace(completions=MockNebiusCompletions())


@profile_tool("read_file")
def read_file(path: str) -> str:
    time.sleep(0.02)
    return f"def handler(): pass  # {path}"


@profile_tool("run_pytest")
def run_pytest(target: str, should_fail: bool = True) -> str:
    time.sleep(0.08)
    if should_fail:
        raise RuntimeError(f"AssertionError in {target}")
    return "1 passed"


def main() -> None:
    store = SQLiteTraceStore(db_path="profiler_traces.db")
    client = wrap_openai_client(MockNebiusClient(), provider="nebius")

    session = ProfilerSession(
        store=store,
        agent_name="demo-coding-agent",
        task_id="bugfix-auth-middleware",
        task_input="fix token validation bug",
        config_snapshot={"model": "nvidia/Nemotron-3_5-Lightning", "max_retries": 3},
        context_limit=32768,
    )

    with session.start():
        client.chat.completions.create(model="nvidia/Nemotron-3_5-Lightning", messages=[{"role": "user", "content": "plan"}])
        read_file("src/auth.py")
        read_file("src/auth.py")  # redundant file read

        for _ in range(2):
            try:
                run_pytest("tests/test_auth.py", should_fail=True)
            except RuntimeError:
                pass

        client.chat.completions.create(model="nvidia/Nemotron-3_5-Lightning", messages=[{"role": "user", "content": "retry"}])
        run_pytest("tests/test_auth.py", should_fail=False)
        client.chat.completions.create(model="nvidia/Nemotron-3_5-Lightning", messages=[{"role": "user", "content": "final"}])

    run = store.get_run(session.run.run_id)
    spans = store.get_spans(session.run.run_id)
    metrics = analyze_run(run, spans)
    store.close()

    console.print(f"\n[bold cyan]Run ID:[/bold cyan] {metrics.run_id}")
    console.print(
        f"Duration: [bold]{metrics.total_duration_ms} ms[/bold] | "
        f"LLM Calls: [bold]{metrics.total_llm_calls}[/bold] | "
        f"Tool Calls: [bold]{metrics.total_tool_calls}[/bold] | "
        f"Total Tokens: [bold]{metrics.total_tokens}[/bold] | "
        f"Prompt Slope: [bold]+{metrics.prompt_growth_slope} tok/step[/bold]\n"
    )

    table = Table(title="Detected Bottlenecks")
    table.add_column("Code", style="bold yellow")
    table.add_column("Severity", style="bold red")
    table.add_column("Summary")

    for flag in metrics.bottlenecks:
        table.add_row(flag.code, flag.severity.value.upper(), flag.summary)

    console.print(table)


if __name__ == "__main__":
    main()