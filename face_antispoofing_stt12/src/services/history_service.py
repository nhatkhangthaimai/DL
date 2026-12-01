"""
Authentication History Service
Coordinates querying, filtering, inspection, CSV export, and deletion via SQLite.
"""

from pathlib import Path
from typing import Any, Dict, List, Optional

from src.database import DatabaseManager, HistoryRepository


class HistoryService:
    """Business logic for local SQLite authentication history."""

    def __init__(self, db_path: str | Path):
        self.db_manager = DatabaseManager(db_path)
        self.repo = HistoryRepository(self.db_manager)

    def set_db_path(self, db_path: str | Path) -> None:
        self.db_manager.set_db_path(db_path)

    def log_attempt(self, payload: Dict[str, Any]) -> int:
        return self.repo.insert_record(
            timestamp=payload["timestamp"],
            predicted_result=payload["predicted_result"],
            confidence=payload["confidence"],
            live_prob=payload.get("live_prob", 0.0),
            spoof_prob=payload.get("spoof_prob", 0.0),
            model_name=payload["model_name"],
            checkpoint_name=payload.get("checkpoint_name", ""),
            authentication_status=payload["authentication_status"],
            processing_time_ms=payload.get("processing_time_ms", 0.0),
            details=payload.get("details", {}),
        )

    def get_records(
        self,
        result_filter: Optional[str] = None,
        date_prefix: Optional[str] = None,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
        sort_desc: bool = True,
        limit: Optional[int] = None,
    ) -> List[Dict[str, Any]]:
        return self.repo.list_records(
            result_filter=result_filter,
            date_prefix=date_prefix,
            start_date=start_date,
            end_date=end_date,
            sort_desc=sort_desc,
            limit=limit,
        )

    def get_record_detail(self, record_id: int) -> Optional[Dict[str, Any]]:
        return self.repo.get_record_by_id(record_id)

    def clear_history(self) -> int:
        return self.repo.clear_all()

    def export_csv(self, csv_path: str | Path, records: Optional[List[Dict[str, Any]]] = None) -> int:
        return self.repo.export_to_csv(csv_path, records=records)
