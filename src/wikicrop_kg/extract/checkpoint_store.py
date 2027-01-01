"""Lưu checkpoint trích xuất bằng SQLite hỗ trợ resume an toàn theo block_id + input_hash."""

from __future__ import annotations

import json
import logging
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)


class CheckpointStore:
    """Kho lưu trữ SQLite cho trạng thái và kết quả trích xuất từng ExtractionBlock."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(str(self.db_path), timeout=30.0, check_same_thread=False)
        self._conn.execute("PRAGMA journal_mode=WAL;")
        self._conn.execute("PRAGMA busy_timeout=30000;")
        self._conn.execute(
            """
            CREATE TABLE IF NOT EXISTS block_extractions (
                block_id TEXT PRIMARY KEY,
                page_id INTEGER NOT NULL,
                run_id TEXT NOT NULL,
                input_hash TEXT NOT NULL,
                prompt_hash TEXT NOT NULL,
                schema_hash TEXT NOT NULL,
                pass_used TEXT NOT NULL,
                model_used TEXT NOT NULL,
                status TEXT NOT NULL,
                result_json TEXT,
                trace_json TEXT,
                error_text TEXT,
                latency_ms INTEGER NOT NULL,
                updated_at REAL NOT NULL
            )
            """
        )
        self._conn.commit()

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def get_succeeded(
        self,
        block_id: str,
        input_hash: str,
        schema_hash: str,
        prompt_hash: str | None = None,
    ) -> dict[str, Any] | None:
        query = (
            "SELECT result_json, trace_json, pass_used, model_used, latency_ms "
            "FROM block_extractions "
            "WHERE block_id = ? AND input_hash = ? AND schema_hash = ? AND status = 'OK'"
        )
        params: list[Any] = [block_id, input_hash, schema_hash]
        if prompt_hash is not None:
            query += " AND prompt_hash = ?"
            params.append(prompt_hash)
        with self._lock:
            row = self._conn.execute(query, params).fetchone()
        if row is None or not row[0]:
            return None
        return {
            "result": json.loads(row[0]),
            "trace": json.loads(row[1]) if row[1] else {},
            "pass_used": row[2],
            "model_used": row[3],
            "latency_ms": row[4],
        }

    def get_pass1_draft(
        self,
        block_id: str,
        input_hash: str,
        schema_hash: str,
        prompt_hash: str,
    ) -> dict[str, Any] | None:
        """Lấy bản nháp Pass 1/2 hợp lệ khi vòng Critic/Glean trước đó bị gián đoạn (checkpoint 2 nấc)."""
        with self._lock:
            row = self._conn.execute(
                """
                SELECT result_json, trace_json, pass_used, model_used, latency_ms
                FROM block_extractions
                WHERE block_id = ? AND input_hash = ? AND schema_hash = ? AND prompt_hash = ? AND status = 'PASS1_OK'
                """,
                (block_id, input_hash, schema_hash, prompt_hash),
            ).fetchone()
        if row is None or not row[0]:
            return None
        return {
            "result": json.loads(row[0]),
            "trace": json.loads(row[1]) if row[1] else {},
            "pass_used": row[2],
            "model_used": row[3],
            "latency_ms": row[4],
        }

    def count_ok_records(
        self,
        valid_input_hashes: dict[str, str] | None = None,
        schema_hash: str | None = None,
        prompt_hash: str | None = None,
    ) -> int:
        with self._lock:
            if valid_input_hashes is None and schema_hash is None and prompt_hash is None:
                row = self._conn.execute(
                    "SELECT count(*) FROM block_extractions WHERE status = 'OK' AND result_json IS NOT NULL"
                ).fetchone()
                return int(row[0]) if row else 0
            rows = self._conn.execute(
                "SELECT block_id, input_hash, schema_hash, prompt_hash FROM block_extractions WHERE status = 'OK' AND result_json IS NOT NULL"
            ).fetchall()
        matched = 0
        for bid, ih, sh, ph in rows:
            if valid_input_hashes is not None and valid_input_hashes.get(bid) != ih:
                continue
            if schema_hash is not None and sh != schema_hash:
                continue
            if prompt_hash is not None and ph != prompt_hash:
                continue
            matched += 1
        return matched

    def save_record(
        self,
        *,
        block_id: str,
        page_id: int,
        run_id: str,
        input_hash: str,
        prompt_hash: str,
        schema_hash: str,
        pass_used: str,
        model_used: str,
        status: str,
        result_dict: dict[str, Any] | None,
        trace_dict: dict[str, Any],
        error_text: str | None,
        latency_ms: int,
    ) -> None:
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO block_extractions (
                    block_id, page_id, run_id, input_hash, prompt_hash, schema_hash,
                    pass_used, model_used, status, result_json, trace_json, error_text,
                    latency_ms, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(block_id) DO UPDATE SET
                    page_id=excluded.page_id,
                    run_id=excluded.run_id,
                    input_hash=excluded.input_hash,
                    prompt_hash=excluded.prompt_hash,
                    schema_hash=excluded.schema_hash,
                    pass_used=excluded.pass_used,
                    model_used=excluded.model_used,
                    status=excluded.status,
                    result_json=excluded.result_json,
                    trace_json=excluded.trace_json,
                    error_text=excluded.error_text,
                    latency_ms=excluded.latency_ms,
                    updated_at=excluded.updated_at
                WHERE NOT (
                    (
                        block_extractions.status = 'OK'
                        AND block_extractions.result_json IS NOT NULL
                        AND excluded.status = 'FAILED'
                        AND block_extractions.input_hash = excluded.input_hash
                        AND block_extractions.schema_hash = excluded.schema_hash
                        AND block_extractions.prompt_hash = excluded.prompt_hash
                    ) OR (
                        block_extractions.status = 'OK'
                        AND block_extractions.result_json IS NOT NULL
                        AND excluded.status = 'PASS1_OK'
                        AND block_extractions.input_hash = excluded.input_hash
                        AND block_extractions.schema_hash = excluded.schema_hash
                        AND block_extractions.prompt_hash = excluded.prompt_hash
                    ) OR (
                        block_extractions.status = 'PASS1_OK'
                        AND excluded.status = 'FAILED'
                        AND block_extractions.input_hash = excluded.input_hash
                        AND block_extractions.schema_hash = excluded.schema_hash
                        AND block_extractions.prompt_hash = excluded.prompt_hash
                    )
                )
                """,
                (
                    block_id,
                    page_id,
                    run_id,
                    input_hash,
                    prompt_hash,
                    schema_hash,
                    pass_used,
                    model_used,
                    status,
                    json.dumps(result_dict, ensure_ascii=False) if result_dict is not None else None,
                    json.dumps(trace_dict, ensure_ascii=False),
                    error_text,
                    latency_ms,
                    time.time(),
                ),
            )
            self._conn.commit()

    def load_all_succeeded(
        self,
        valid_input_hashes: dict[str, str] | None = None,
        schema_hash: str | None = None,
        prompt_hash: str | None = None,
    ) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT block_id, page_id, pass_used, model_used, result_json, trace_json, latency_ms, input_hash, schema_hash, prompt_hash
                FROM block_extractions
                WHERE status = 'OK' AND result_json IS NOT NULL
                ORDER BY page_id, block_id
                """
            ).fetchall()
        out: list[dict[str, Any]] = []
        for r in rows:
            bid, ih = r[0], r[7]
            if valid_input_hashes is not None and valid_input_hashes.get(bid) != ih:
                continue
            if schema_hash is not None and r[8] != schema_hash:
                logger.warning("Skipping checkpoint %s with incompatible schema hash", bid)
                continue
            if prompt_hash is not None and r[9] != prompt_hash:
                logger.warning("Skipping checkpoint %s with incompatible prompt hash", bid)
                continue
            try:
                result = json.loads(r[4])
                trace = json.loads(r[5]) if r[5] else {}
            except (TypeError, ValueError, json.JSONDecodeError):
                logger.warning("Skipping checkpoint %s with invalid JSON", bid)
                continue
            out.append({
                "block_id": bid,
                "page_id": r[1],
                "pass_used": r[2],
                "model_used": r[3],
                "result": result,
                "trace": trace,
                "latency_ms": r[6],
            })
        return out
