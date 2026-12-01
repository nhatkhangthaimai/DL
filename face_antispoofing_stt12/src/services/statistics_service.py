"""
Statistics & Analytics Service
Computes prediction-history summaries and chart series from SQLite records.
Note: Prediction ratios reflect recorded system outputs only, not Ground Truth Accuracy.
"""

from collections import defaultdict
from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional, Tuple

from .history_service import HistoryService


class StatisticsService:
    """Computes aggregated analytics from SQLite authentication history."""

    def __init__(self, history_service: HistoryService):
        self.history_service = history_service

    @staticmethod
    def resolve_date_range(period: str) -> Tuple[Optional[str], Optional[str]]:
        today = datetime.now().date()
        p = period.lower()
        if p == "today":
            d_str = today.strftime("%Y-%m-%d")
            return d_str, d_str
        if p in ("7d", "7_days"):
            return (today - timedelta(days=6)).strftime("%Y-%m-%d"), today.strftime("%Y-%m-%d")
        if p in ("30d", "30_days"):
            return (today - timedelta(days=29)).strftime("%Y-%m-%d"), today.strftime("%Y-%m-%d")
        return None, None

    def get_summary(self, period: str = "all") -> Dict[str, Any]:
        start_date, end_date = self.resolve_date_range(period)
        records = self.history_service.get_records(
            start_date=start_date,
            end_date=end_date,
            sort_desc=False,
        )

        total = len(records)
        live_count = sum(1 for r in records if r["predicted_result"] == "LIVE")
        spoof_count = sum(1 for r in records if r["predicted_result"] == "SPOOF")
        uncertain_count = sum(1 for r in records if r["predicted_result"] == "UNCERTAIN")

        auth_success = sum(1 for r in records if "SUCCESS" in r["authentication_status"])
        auth_failed = sum(1 for r in records if "FAILED" in r["authentication_status"])

        live_rate = (live_count / total * 100.0) if total > 0 else 0.0
        spoof_rate = (spoof_count / total * 100.0) if total > 0 else 0.0
        avg_latency = (
            sum(float(r.get("processing_time_ms", 0.0)) for r in records) / total
            if total > 0
            else 0.0
        )

        # Daily breakdown sorted chronologically
        daily: Dict[str, Dict[str, int]] = defaultdict(lambda: {"LIVE": 0, "SPOOF": 0, "UNCERTAIN": 0})
        for r in records:
            day = str(r["timestamp"])[:10]
            res_key = r["predicted_result"]
            if res_key not in ("LIVE", "SPOOF", "UNCERTAIN"):
                res_key = "UNCERTAIN"
            daily[day][res_key] += 1

        days_sorted = sorted(daily.keys())
        daily_series = {
            "dates": days_sorted,
            "live": [daily[d]["LIVE"] for d in days_sorted],
            "spoof": [daily[d]["SPOOF"] for d in days_sorted],
            "uncertain": [daily[d]["UNCERTAIN"] for d in days_sorted],
        }

        return {
            "period": period,
            "total_checks": total,
            "live_count": live_count,
            "spoof_count": spoof_count,
            "uncertain_count": uncertain_count,
            "auth_success_count": auth_success,
            "auth_failed_count": auth_failed,
            "live_rate_pct": live_rate,
            "spoof_rate_pct": spoof_rate,
            "avg_latency_ms": avg_latency,
            "daily_series": daily_series,
        }
