"""
Persistent SQLite history and analytics store for TokenFlow.
"""

from __future__ import annotations

from contextlib import closing
import json
import os
import sqlite3
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional


_DEFAULT_DB_PATH = Path(__file__).resolve().parents[2] / "data" / "tokenflow.db"


class HistoryStore:
    def __init__(self, db_path: Optional[str | Path] = None) -> None:
        resolved = db_path or os.environ.get("TOKENFLOW_DB_PATH") or _DEFAULT_DB_PATH
        self.db_path = Path(resolved)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=10.0)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        with self._lock:
            with closing(self._connect()) as conn:
                with conn:
                    conn.execute(
                        """
                        CREATE TABLE IF NOT EXISTS runs (
                            id TEXT PRIMARY KEY,
                            filename TEXT NOT NULL,
                            source_type TEXT,
                            query TEXT,
                            created_at TEXT NOT NULL,
                            original_tokens INTEGER NOT NULL DEFAULT 0,
                            optimized_tokens INTEGER NOT NULL DEFAULT 0,
                            token_reduction_rate REAL NOT NULL DEFAULT 0.0,
                            bertscore_f1 REAL,
                            rouge1_f1 REAL,
                            rougeL_f1 REAL,
                            result_json TEXT NOT NULL
                        )
                        """
                    )
                    conn.execute(
                        "CREATE INDEX IF NOT EXISTS idx_runs_created_at ON runs (created_at DESC)"
                    )

    def add(self, result: Dict[str, Any], query: str = "") -> None:
        metrics = result.get("metrics") or {}
        source = result.get("source") or {}
        evaluation = result.get("evaluation") or {}
        created_at = datetime.now(timezone.utc).isoformat()

        with self._lock:
            with closing(self._connect()) as conn:
                with conn:
                    conn.execute(
                        """
                        INSERT OR REPLACE INTO runs (
                            id, filename, source_type, query, created_at,
                            original_tokens, optimized_tokens, token_reduction_rate,
                            bertscore_f1, rouge1_f1, rougeL_f1, result_json
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            result.get("id"),
                            result.get("filename", ""),
                            source.get("source_type"),
                            query or "",
                            created_at,
                            int(metrics.get("original_tokens", 0)),
                            int(metrics.get("optimized_tokens", 0)),
                            float(metrics.get("token_reduction_rate", 0.0)),
                            evaluation.get("bertscore_f1"),
                            evaluation.get("rouge1_f1"),
                            evaluation.get("rougeL_f1"),
                            json.dumps(result),
                        ),
                    )

    def items(self, limit: int = 50) -> List[Dict[str, Any]]:
        with self._lock:
            with closing(self._connect()) as conn:
                rows = conn.execute(
                    """
                    SELECT id, filename, source_type, created_at, result_json
                    FROM runs
                    ORDER BY created_at DESC
                    LIMIT ?
                    """,
                    (int(limit),),
                ).fetchall()

        summaries: List[Dict[str, Any]] = []
        for row in rows:
            try:
                data = json.loads(row["result_json"])
            except Exception:
                data = {}
            summaries.append(
                {
                    "id": row["id"],
                    "filename": row["filename"],
                    "source_type": row["source_type"],
                    "created_at": row["created_at"],
                    "metrics": data.get("metrics", {}),
                    "evaluation": data.get("evaluation"),
                }
            )
        return summaries

    def get(self, run_id: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            with closing(self._connect()) as conn:
                row = conn.execute(
                    "SELECT result_json FROM runs WHERE id = ?",
                    (run_id,),
                ).fetchone()
        if row is None:
            return None
        try:
            return json.loads(row["result_json"])
        except Exception:
            return None

    def analytics(self) -> Dict[str, Any]:
        with self._lock:
            with closing(self._connect()) as conn:
                totals = conn.execute(
                    """
                    SELECT
                        COUNT(*) AS total_runs,
                        COALESCE(SUM(original_tokens), 0) AS total_original_tokens,
                        COALESCE(SUM(optimized_tokens), 0) AS total_optimized_tokens,
                        COALESCE(AVG(token_reduction_rate), 0.0) AS avg_reduction_rate,
                        AVG(bertscore_f1) AS avg_bertscore_f1,
                        AVG(rougeL_f1) AS avg_rougeL_f1
                    FROM runs
                    """
                ).fetchone()

                by_type_rows = conn.execute(
                    """
                    SELECT COALESCE(source_type, 'unknown') AS source_type, COUNT(*) AS cnt
                    FROM runs
                    GROUP BY COALESCE(source_type, 'unknown')
                    ORDER BY cnt DESC
                    """
                ).fetchall()

        total_orig = int(totals["total_original_tokens"])
        total_opt = int(totals["total_optimized_tokens"])
        return {
            "total_runs": int(totals["total_runs"]),
            "total_original_tokens": total_orig,
            "total_optimized_tokens": total_opt,
            "total_tokens_saved": max(0, total_orig - total_opt),
            "avg_reduction_rate": round(float(totals["avg_reduction_rate"]), 2),
            "avg_bertscore_f1": (
                round(float(totals["avg_bertscore_f1"]), 4)
                if totals["avg_bertscore_f1"] is not None
                else None
            ),
            "avg_rougeL_f1": (
                round(float(totals["avg_rougeL_f1"]), 4)
                if totals["avg_rougeL_f1"] is not None
                else None
            ),
            "by_source_type": {r["source_type"]: int(r["cnt"]) for r in by_type_rows},
        }

    def clear(self) -> None:
        with self._lock:
            with closing(self._connect()) as conn:
                with conn:
                    conn.execute("DELETE FROM runs")


history_store = HistoryStore()
