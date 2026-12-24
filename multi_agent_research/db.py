"""SQLite persistence layer using strictly parameterized queries."""

from __future__ import annotations

import json
import os
import sqlite3
import tempfile
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def get_default_db_path() -> Path:
    """Return writable SQLite path, using /tmp on serverless platforms like Netlify."""
    env_path = os.environ.get("RESEARCH_DB_PATH")
    if env_path:
        return Path(env_path)
    if os.environ.get("NETLIFY") or os.environ.get("AWS_LAMBDA_FUNCTION_NAME"):
        return Path(tempfile.gettempdir()) / "research.db"
    return Path(__file__).resolve().parent / "research.db"


DEFAULT_DB_PATH = get_default_db_path()


def _connect(db_path: str | Path = DEFAULT_DB_PATH) -> sqlite3.Connection:
    path = Path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path))
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    return conn


def init_db(db_path: str | Path = DEFAULT_DB_PATH) -> None:
    """Auto-create runs, agent_traces, and retrieved_chunks tables."""
    with _connect(db_path) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS runs (
                id TEXT PRIMARY KEY,
                query TEXT NOT NULL,
                answer TEXT NOT NULL,
                sub_queries_json TEXT NOT NULL,
                overall_confidence REAL NOT NULL,
                coverage_score REAL NOT NULL,
                retries_used INTEGER NOT NULL DEFAULT 0,
                total_duration_ms REAL NOT NULL,
                created_at TEXT NOT NULL
            );
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS agent_traces (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                run_id TEXT NOT NULL,
                step_order INTEGER NOT NULL,
                agent_name TEXT NOT NULL,
                attempt INTEGER NOT NULL,
                status TEXT NOT NULL,
                duration_ms REAL NOT NULL,
                confidence REAL NOT NULL,
                summary TEXT NOT NULL,
                details_json TEXT NOT NULL,
                created_at TEXT NOT NULL,
                FOREIGN KEY (run_id) REFERENCES runs(id) ON DELETE CASCADE
            );
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS retrieved_chunks (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                run_id TEXT NOT NULL,
                rank_order INTEGER NOT NULL,
                chunk_id TEXT NOT NULL,
                citation TEXT NOT NULL,
                filename TEXT NOT NULL,
                section TEXT NOT NULL,
                score REAL NOT NULL,
                ml_score REAL NOT NULL,
                features_json TEXT NOT NULL,
                excerpt TEXT NOT NULL,
                content TEXT NOT NULL,
                matched_sub_queries_json TEXT NOT NULL,
                FOREIGN KEY (run_id) REFERENCES runs(id) ON DELETE CASCADE
            );
            """
        )
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_agent_traces_run_id ON agent_traces(run_id);"
        )
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_retrieved_chunks_run_id ON retrieved_chunks(run_id);"
        )
        conn.commit()


def save_run(result: dict[str, Any], db_path: str | Path = DEFAULT_DB_PATH) -> str:
    """Persist a full research run, agent trace steps, and retrieved chunks."""
    run_id = result.get("run_id") or str(uuid.uuid4())
    created_at = result.get("created_at") or datetime.now(timezone.utc).isoformat()

    with _connect(db_path) as conn:
        conn.execute(
            """
            INSERT INTO runs (
                id, query, answer, sub_queries_json,
                overall_confidence, coverage_score, retries_used,
                total_duration_ms, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?);
            """,
            (
                run_id,
                str(result["query"]),
                str(result["answer"]),
                json.dumps(result.get("sub_queries", [])),
                float(result.get("overall_confidence", 0.0)),
                float(result.get("coverage_score", 0.0)),
                int(result.get("retries_used", 0)),
                float(result.get("total_duration_ms", 0.0)),
                created_at,
            ),
        )

        for idx, step in enumerate(result.get("trace", []), start=1):
            conn.execute(
                """
                INSERT INTO agent_traces (
                    run_id, step_order, agent_name, attempt, status,
                    duration_ms, confidence, summary, details_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
                """,
                (
                    run_id,
                    idx,
                    str(step["agent"]),
                    int(step.get("attempt", 1)),
                    str(step.get("status", "completed")),
                    float(step.get("duration_ms", 0.0)),
                    float(step.get("confidence", 0.0)),
                    str(step.get("summary", "")),
                    json.dumps(step.get("details", {})),
                    created_at,
                ),
            )

        for rank, chunk in enumerate(result.get("sources", []), start=1):
            conn.execute(
                """
                INSERT INTO retrieved_chunks (
                    run_id, rank_order, chunk_id, citation, filename, section,
                    score, ml_score, features_json, excerpt, content,
                    matched_sub_queries_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
                """,
                (
                    run_id,
                    rank,
                    str(chunk.get("chunk_id", f"{chunk['filename']}#{chunk['section']}")),
                    str(chunk["citation"]),
                    str(chunk["filename"]),
                    str(chunk["section"]),
                    float(chunk.get("score", 0.0)),
                    float(chunk.get("ml_score", 0.0)),
                    json.dumps(chunk.get("features", {})),
                    str(chunk.get("excerpt", "")),
                    str(chunk.get("content", "")),
                    json.dumps(chunk.get("matched_sub_queries", [])),
                ),
            )
        conn.commit()
    return run_id


def list_runs(limit: int = 25, db_path: str | Path = DEFAULT_DB_PATH) -> list[dict[str, Any]]:
    """Return recent research run summaries ordered newest first."""
    safe_limit = max(1, min(int(limit), 100))
    with _connect(db_path) as conn:
        rows = conn.execute(
            """
            SELECT
                r.id,
                r.query,
                r.overall_confidence,
                r.coverage_score,
                r.retries_used,
                r.total_duration_ms,
                r.created_at,
                (SELECT COUNT(*) FROM retrieved_chunks c WHERE c.run_id = r.id) AS source_count,
                (SELECT COUNT(*) FROM agent_traces t WHERE t.run_id = r.id) AS trace_count
            FROM runs r
            ORDER BY r.created_at DESC, r.rowid DESC
            LIMIT ?;
            """,
            (safe_limit,),
        ).fetchall()

    return [
        {
            "id": row["id"],
            "query": row["query"],
            "overall_confidence": row["overall_confidence"],
            "coverage_score": row["coverage_score"],
            "retries_used": row["retries_used"],
            "total_duration_ms": row["total_duration_ms"],
            "created_at": row["created_at"],
            "source_count": row["source_count"],
            "trace_count": row["trace_count"],
        }
        for row in rows
    ]


def get_run(run_id: str, db_path: str | Path = DEFAULT_DB_PATH) -> dict[str, Any] | None:
    """Fetch complete details for a single run ID including trace and chunks."""
    with _connect(db_path) as conn:
        run_row = conn.execute(
            """
            SELECT id, query, answer, sub_queries_json,
                   overall_confidence, coverage_score, retries_used,
                   total_duration_ms, created_at
            FROM runs
            WHERE id = ?;
            """,
            (run_id,),
        ).fetchone()
        if run_row is None:
            return None

        trace_rows = conn.execute(
            """
            SELECT step_order, agent_name, attempt, status,
                   duration_ms, confidence, summary, details_json
            FROM agent_traces
            WHERE run_id = ?
            ORDER BY step_order ASC;
            """,
            (run_id,),
        ).fetchall()

        chunk_rows = conn.execute(
            """
            SELECT rank_order, chunk_id, citation, filename, section,
                   score, ml_score, features_json, excerpt, content,
                   matched_sub_queries_json
            FROM retrieved_chunks
            WHERE run_id = ?
            ORDER BY rank_order ASC;
            """,
            (run_id,),
        ).fetchall()

    return {
        "run_id": run_row["id"],
        "id": run_row["id"],
        "query": run_row["query"],
        "answer": run_row["answer"],
        "sub_queries": json.loads(run_row["sub_queries_json"]),
        "overall_confidence": run_row["overall_confidence"],
        "coverage_score": run_row["coverage_score"],
        "retries_used": run_row["retries_used"],
        "total_duration_ms": run_row["total_duration_ms"],
        "created_at": run_row["created_at"],
        "trace": [
            {
                "step_order": r["step_order"],
                "agent": r["agent_name"],
                "attempt": r["attempt"],
                "status": r["status"],
                "duration_ms": r["duration_ms"],
                "confidence": r["confidence"],
                "summary": r["summary"],
                "details": json.loads(r["details_json"]),
            }
            for r in trace_rows
        ],
        "sources": [
            {
                "rank_order": c["rank_order"],
                "chunk_id": c["chunk_id"],
                "citation": c["citation"],
                "filename": c["filename"],
                "section": c["section"],
                "score": c["score"],
                "ml_score": c["ml_score"],
                "features": json.loads(c["features_json"]),
                "excerpt": c["excerpt"],
                "content": c["content"],
                "matched_sub_queries": json.loads(c["matched_sub_queries_json"]),
            }
            for c in chunk_rows
        ],
    }


def delete_run(run_id: str, db_path: str | Path = DEFAULT_DB_PATH) -> bool:
    """Delete a run and its cascading trace/chunk records."""
    with _connect(db_path) as conn:
        cur = conn.execute("DELETE FROM runs WHERE id = ?;", (run_id,))
        conn.commit()
        return cur.rowcount > 0


def get_stats(db_path: str | Path = DEFAULT_DB_PATH) -> dict[str, Any]:
    """Compute aggregate research run analytics from SQLite."""
    with _connect(db_path) as conn:
        row = conn.execute(
            """
            SELECT
                COUNT(*) AS total_runs,
                COALESCE(AVG(overall_confidence), 0.0) AS avg_confidence,
                COALESCE(AVG(coverage_score), 0.0) AS avg_coverage,
                COALESCE(AVG(total_duration_ms), 0.0) AS avg_duration_ms,
                COALESCE(SUM(CASE WHEN retries_used > 0 THEN 1 ELSE 0 END), 0) AS retry_runs
            FROM runs;
            """
        ).fetchone()
        chunk_count_row = conn.execute(
            "SELECT COUNT(*) AS total_citations FROM retrieved_chunks;"
        ).fetchone()

    total_runs = int(row["total_runs"])
    retry_runs = int(row["retry_runs"])
    return {
        "total_runs": total_runs,
        "avg_confidence": round(float(row["avg_confidence"]), 4),
        "avg_coverage": round(float(row["avg_coverage"]), 4),
        "avg_duration_ms": round(float(row["avg_duration_ms"]), 2),
        "retry_runs": retry_runs,
        "retry_rate": round(retry_runs / total_runs, 4) if total_runs else 0.0,
        "total_citations": int(chunk_count_row["total_citations"]),
    }
