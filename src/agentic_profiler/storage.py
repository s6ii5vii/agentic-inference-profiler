import json
import sqlite3
from pathlib import Path

from agentic_profiler.redactor import hash_payload, redact_text
from agentic_profiler.schemas import AgentRun, ClientMetrics, ExecutionStatus, RuntimeMetrics, SpanType, TraceSpan


class SQLiteTraceStore:
    # persistent sqlite trace store with wal mode for concurrent local writes

    def __init__(self, db_path: str | Path = "profiler_traces.db", store_payloads: bool = True) -> None:
        self.db_path = str(db_path)
        self.store_payloads = store_payloads
        self._conn = sqlite3.connect(self.db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._init_db()

    def _init_db(self) -> None:
        with self._conn:
            self._conn.execute("PRAGMA journal_mode=WAL;")
            self._conn.execute("PRAGMA foreign_keys=ON;")
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS agent_runs (
                    run_id TEXT PRIMARY KEY,
                    agent_name TEXT NOT NULL,
                    agent_version TEXT NOT NULL,
                    task_id TEXT NOT NULL,
                    task_hash TEXT NOT NULL,
                    config_snapshot TEXT NOT NULL,
                    status TEXT NOT NULL,
                    task_passed INTEGER,
                    started_at TEXT NOT NULL,
                    ended_at TEXT
                );
                """
            )
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS trace_spans (
                    span_id TEXT PRIMARY KEY,
                    run_id TEXT NOT NULL,
                    parent_span_id TEXT,
                    step_index INTEGER NOT NULL,
                    span_type TEXT NOT NULL,
                    name TEXT NOT NULL,
                    provider TEXT,
                    status TEXT NOT NULL,
                    error_type TEXT,
                    started_at TEXT NOT NULL,
                    ended_at TEXT,
                    input_hash TEXT,
                    redacted_input TEXT,
                    redacted_output TEXT,
                    client_metrics TEXT NOT NULL,
                    runtime_metrics TEXT NOT NULL,
                    metadata TEXT NOT NULL,
                    FOREIGN KEY (run_id) REFERENCES agent_runs(run_id) ON DELETE CASCADE
                );
                """
            )
            self._conn.execute("CREATE INDEX IF NOT EXISTS idx_spans_run_id ON trace_spans(run_id, step_index);")

    def save_run(self, run: AgentRun) -> None:
        # upsert run metadata in-place without triggering on-delete-cascade on child spans
        task_passed_int = None if run.task_passed is None else int(run.task_passed)
        with self._conn:
            self._conn.execute(
                """
                INSERT INTO agent_runs (
                    run_id, agent_name, agent_version, task_id, task_hash,
                    config_snapshot, status, task_passed, started_at, ended_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(run_id) DO UPDATE SET
                    status = excluded.status,
                    task_passed = excluded.task_passed,
                    ended_at = excluded.ended_at;
                """,
                (
                    run.run_id,
                    run.agent_name,
                    run.agent_version,
                    run.task_id,
                    run.task_hash,
                    json.dumps(run.config_snapshot),
                    run.status.value,
                    task_passed_int,
                    run.started_at.isoformat(),
                    run.ended_at.isoformat() if run.ended_at else None,
                ),
            )

    def save_span(self, span: TraceSpan) -> None:
        # compute hash before redaction so duplicate detection remains exact
        computed_hash = span.input_hash or hash_payload(span.redacted_input)
        clean_input = redact_text(span.redacted_input) if self.store_payloads else None
        clean_output = redact_text(span.redacted_output) if self.store_payloads else None

        with self._conn:
            self._conn.execute(
                """
                INSERT OR REPLACE INTO trace_spans (
                    span_id, run_id, parent_span_id, step_index, span_type,
                    name, provider, status, error_type, started_at, ended_at,
                    input_hash, redacted_input, redacted_output,
                    client_metrics, runtime_metrics, metadata
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
                """,
                (
                    span.span_id,
                    span.run_id,
                    span.parent_span_id,
                    span.step_index,
                    span.span_type.value,
                    span.name,
                    span.provider,
                    span.status.value,
                    span.error_type,
                    span.started_at.isoformat(),
                    span.ended_at.isoformat() if span.ended_at else None,
                    computed_hash,
                    clean_input,
                    clean_output,
                    span.client_metrics.model_dump_json(),
                    span.runtime_metrics.model_dump_json(),
                    json.dumps(span.metadata),
                ),
            )

    def get_run(self, run_id: str) -> AgentRun | None:
        row = self._conn.execute("SELECT * FROM agent_runs WHERE run_id = ?;", (run_id,)).fetchone()
        if row is None:
            return None
        return AgentRun(
            run_id=row["run_id"],
            agent_name=row["agent_name"],
            agent_version=row["agent_version"],
            task_id=row["task_id"],
            task_hash=row["task_hash"],
            config_snapshot=json.loads(row["config_snapshot"]),
            status=ExecutionStatus(row["status"]),
            task_passed=None if row["task_passed"] is None else bool(row["task_passed"]),
            started_at=row["started_at"],
            ended_at=row["ended_at"],
        )

    def get_spans(self, run_id: str) -> list[TraceSpan]:
        rows = self._conn.execute(
            "SELECT * FROM trace_spans WHERE run_id = ? ORDER BY step_index ASC;",
            (run_id,),
        ).fetchall()
        spans: list[TraceSpan] = []
        for row in rows:
            spans.append(
                TraceSpan(
                    span_id=row["span_id"],
                    run_id=row["run_id"],
                    parent_span_id=row["parent_span_id"],
                    step_index=row["step_index"],
                    span_type=SpanType(row["span_type"]),
                    name=row["name"],
                    provider=row["provider"],
                    status=ExecutionStatus(row["status"]),
                    error_type=row["error_type"],
                    started_at=row["started_at"],
                    ended_at=row["ended_at"],
                    input_hash=row["input_hash"],
                    redacted_input=row["redacted_input"],
                    redacted_output=row["redacted_output"],
                    client_metrics=ClientMetrics.model_validate_json(row["client_metrics"]),
                    runtime_metrics=RuntimeMetrics.model_validate_json(row["runtime_metrics"]),
                    metadata=json.loads(row["metadata"]),
                )
            )
        return spans

    def close(self) -> None:
        self._conn.close()