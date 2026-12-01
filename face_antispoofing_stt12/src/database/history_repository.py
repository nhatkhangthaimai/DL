"""
Repository for Authentication History CRUD, Filtering, CSV Export, and Aggregations.
"""

import csv
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

from .database import DatabaseManager


class HistoryRepository:
    """Data-access layer over the `authentication_history` SQLite table."""

    def __init__(self, db_manager: DatabaseManager):
        self.db = db_manager

    def insert_record(
        self,
        timestamp: str,
        predicted_result: str,
        confidence: float,
        live_prob: float,
        spoof_prob: float,
        model_name: str,
        checkpoint_name: str,
        authentication_status: str,
        processing_time_ms: float,
        details: Optional[Dict[str, Any]] = None,
    ) -> int:
        """Inserts one authentication attempt record and returns its row ID."""
        details_str = json.dumps(details or {}, ensure_ascii=False)
        with self.db.connect() as conn:
            cursor = conn.execute(
                """
                INSERT INTO authentication_history (
                    timestamp, predicted_result, confidence, live_prob, spoof_prob,
                    model_name, checkpoint_name, authentication_status,
                    processing_time_ms, details_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    timestamp,
                    predicted_result,
                    float(confidence),
                    float(live_prob),
                    float(spoof_prob),
                    model_name,
                    checkpoint_name,
                    authentication_status,
                    float(processing_time_ms),
                    details_str,
                ),
            )
            return int(cursor.lastrowid)

    def list_records(
        self,
        result_filter: Optional[str] = None,
        date_prefix: Optional[str] = None,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
        sort_desc: bool = True,
        limit: Optional[int] = None,
    ) -> List[Dict[str, Any]]:
        """Queries history records with optional result and date filters."""
        clauses: List[str] = []
        params: List[Any] = []

        if result_filter and result_filter.upper() not in ("ALL", ""):
            clauses.append("predicted_result = ?")
            params.append(result_filter.upper())

        if date_prefix and date_prefix.strip():
            clauses.append("timestamp LIKE ?")
            params.append(f"{date_prefix.strip()}%")

        if start_date and start_date.strip():
            clauses.append("substr(timestamp, 1, 10) >= ?")
            params.append(start_date.strip())

        if end_date and end_date.strip():
            clauses.append("substr(timestamp, 1, 10) <= ?")
            params.append(end_date.strip())

        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        order_sql = "ORDER BY timestamp DESC, id DESC" if sort_desc else "ORDER BY timestamp ASC, id ASC"
        limit_sql = f"LIMIT {int(limit)}" if limit is not None else ""

        query = f"""
            SELECT id, timestamp, predicted_result, confidence, live_prob, spoof_prob,
                   model_name, checkpoint_name, authentication_status,
                   processing_time_ms, details_json
            FROM authentication_history
            {where_sql}
            {order_sql}
            {limit_sql}
        """

        with self.db.connect() as conn:
            rows = conn.execute(query, params).fetchall()

        records: List[Dict[str, Any]] = []
        for row in rows:
            item = dict(row)
            try:
                item["details"] = json.loads(item.get("details_json") or "{}")
            except json.JSONDecodeError:
                item["details"] = {}
            records.append(item)
        return records

    def get_record_by_id(self, record_id: int) -> Optional[Dict[str, Any]]:
        """Returns a single authentication record by ID, or None if missing."""
        with self.db.connect() as conn:
            row = conn.execute(
                """
                SELECT id, timestamp, predicted_result, confidence, live_prob, spoof_prob,
                       model_name, checkpoint_name, authentication_status,
                       processing_time_ms, details_json
                FROM authentication_history
                WHERE id = ?
                """,
                (int(record_id),),
            ).fetchone()

        if row is None:
            return None
        item = dict(row)
        try:
            item["details"] = json.loads(item.get("details_json") or "{}")
        except json.JSONDecodeError:
            item["details"] = {}
        return item

    def clear_all(self) -> int:
        """Deletes all records from authentication_history and returns count deleted."""
        with self.db.connect() as conn:
            cursor = conn.execute("DELETE FROM authentication_history")
            return int(cursor.rowcount)

    def export_to_csv(self, csv_path: str | Path, records: Optional[List[Dict[str, Any]]] = None) -> int:
        """Exports given records (or all records) to a UTF-8 CSV file."""
        rows = records if records is not None else self.list_records()
        out_path = Path(csv_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)

        fieldnames = [
            "id",
            "timestamp",
            "predicted_result",
            "confidence",
            "live_prob",
            "spoof_prob",
            "model_name",
            "checkpoint_name",
            "authentication_status",
            "processing_time_ms",
        ]

        with open(out_path, "w", newline="", encoding="utf-8-sig") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            for r in rows:
                writer.writerow({k: r.get(k, "") for k in fieldnames})

        return len(rows)
