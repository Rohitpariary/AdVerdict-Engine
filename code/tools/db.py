"""SQLite and Markdown dataset retrieval tools with strict as_of cutoff enforcement."""

from __future__ import annotations

import csv
import re
import sqlite3
from pathlib import Path
from typing import Any

from config import CAMPAIGN_BRIEFS_DIR, DATASET_DIR


class DatasetRepository:
    """Read-only interface to campaign briefs, SQLite tables, and CSV requests."""

    def __init__(self, dataset_dir: Path = DATASET_DIR, briefs_dir: Path = CAMPAIGN_BRIEFS_DIR) -> None:
        self.dataset_dir = dataset_dir
        self.briefs_dir = briefs_dir
        self._briefs_by_campaign: dict[str, dict[str, Any]] = {}
        self._load_briefs()

        self._conns: dict[str, sqlite3.Connection] = {}
        for db_name in (
            "case_scopes",
            "delivery_report",
            "outcome_reports",
            "secondary_reports",
            "ad_limits",
            "ab_tests",
            "video_segment_metrics",
            "ads",
        ):
            db_path = self.dataset_dir / f"{db_name}.sqlite"
            conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True, check_same_thread=False)
            conn.row_factory = sqlite3.Row
            self._conns[db_name] = conn

    def close(self) -> None:
        for conn in self._conns.values():
            conn.close()
        self._conns.clear()

    def _load_briefs(self) -> None:
        for md_path in sorted(self.briefs_dir.glob("*.md")):
            text = md_path.read_text(encoding="utf-8")
            m = re.search(r"\*\*Campaign ID\*\*\s+`([^`]+)`", text)
            if m:
                cid = m.group(1).strip()
                title = text.splitlines()[0].lstrip("# ").strip() if text.splitlines() else md_path.stem
                self._briefs_by_campaign[cid] = {
                    "campaign_id": cid,
                    "title": title,
                    "file": str(md_path.relative_to(self.dataset_dir.parent)),
                    "content": text,
                }

    def get_campaign_brief(self, campaign_id: str) -> dict[str, Any] | None:
        return self._briefs_by_campaign.get(campaign_id)

    def load_requests(self, filename: str = "marketing_requests.csv") -> list[dict[str, str]]:
        path = self.dataset_dir / filename
        with path.open("r", encoding="utf-8", newline="") as f:
            return list(csv.DictReader(f))

    def get_case_scopes(self, case_id: str) -> list[dict[str, Any]]:
        rows = self._conns["case_scopes"].execute(
            "SELECT * FROM case_scopes WHERE case_id = ? ORDER BY scope_id",
            (case_id,),
        ).fetchall()
        return [dict(r) for r in rows]

    def get_scope(self, scope_id: str) -> dict[str, Any] | None:
        row = self._conns["case_scopes"].execute(
            "SELECT * FROM case_scopes WHERE scope_id = ?",
            (scope_id,),
        ).fetchone()
        return dict(row) if row else None

    def get_deliveries_for_scope(self, scope_id: str) -> list[dict[str, Any]]:
        rows = self._conns["delivery_report"].execute(
            "SELECT * FROM delivery_report WHERE scope_id = ? ORDER BY delivery_id",
            (scope_id,),
        ).fetchall()
        return [dict(r) for r in rows]

    def get_delivery(self, delivery_id: str) -> dict[str, Any] | None:
        row = self._conns["delivery_report"].execute(
            "SELECT * FROM delivery_report WHERE delivery_id = ?",
            (delivery_id,),
        ).fetchone()
        return dict(row) if row else None

    def get_deliveries_for_ad(self, ad_id: str) -> list[dict[str, Any]]:
        rows = self._conns["delivery_report"].execute(
            "SELECT * FROM delivery_report WHERE ad_id = ? ORDER BY delivery_date, delivery_id",
            (ad_id,),
        ).fetchall()
        return [dict(r) for r in rows]

    def get_ad(self, ad_id: str) -> dict[str, Any] | None:
        row = self._conns["ads"].execute(
            "SELECT * FROM ads WHERE ad_id = ?",
            (ad_id,),
        ).fetchone()
        return dict(row) if row else None

    def get_campaign_ads(self, campaign_id: str, ad_source: str | None = None) -> list[dict[str, Any]]:
        if ad_source:
            rows = self._conns["ads"].execute(
                "SELECT * FROM ads WHERE campaign_id = ? AND ad_source = ? ORDER BY ad_id",
                (campaign_id, ad_source),
            ).fetchall()
        else:
            rows = self._conns["ads"].execute(
                "SELECT * FROM ads WHERE campaign_id = ? ORDER BY ad_id",
                (campaign_id,),
            ).fetchall()
        return [dict(r) for r in rows]

    def get_outcomes(self, delivery_id: str, as_of: str | None = None) -> list[dict[str, Any]]:
        if as_of:
            rows = self._conns["outcome_reports"].execute(
                "SELECT * FROM outcome_reports WHERE delivery_id = ? AND reported_on <= ? ORDER BY reported_on, report_id",
                (delivery_id, as_of),
            ).fetchall()
        else:
            rows = self._conns["outcome_reports"].execute(
                "SELECT * FROM outcome_reports WHERE delivery_id = ? ORDER BY reported_on, report_id",
                (delivery_id,),
            ).fetchall()
        return [dict(r) for r in rows]

    def get_all_outcomes_raw(self, delivery_id: str) -> list[dict[str, Any]]:
        rows = self._conns["outcome_reports"].execute(
            "SELECT * FROM outcome_reports WHERE delivery_id = ? ORDER BY reported_on, report_id",
            (delivery_id,),
        ).fetchall()
        return [dict(r) for r in rows]

    def get_secondary_reports(self, delivery_id: str, as_of: str | None = None) -> list[dict[str, Any]]:
        if as_of:
            rows = self._conns["secondary_reports"].execute(
                "SELECT * FROM secondary_reports WHERE delivery_id = ? AND reported_on <= ? ORDER BY reported_on, report_id",
                (delivery_id, as_of),
            ).fetchall()
        else:
            rows = self._conns["secondary_reports"].execute(
                "SELECT * FROM secondary_reports WHERE delivery_id = ? ORDER BY reported_on, report_id",
                (delivery_id,),
            ).fetchall()
        return [dict(r) for r in rows]

    def get_all_secondary_raw(self, delivery_id: str) -> list[dict[str, Any]]:
        rows = self._conns["secondary_reports"].execute(
            "SELECT * FROM secondary_reports WHERE delivery_id = ? ORDER BY reported_on, report_id",
            (delivery_id,),
        ).fetchall()
        return [dict(r) for r in rows]

    def get_ad_limits(self, scope_id: str, ad_id: str, as_of: str | None = None) -> list[dict[str, Any]]:
        if as_of:
            rows = self._conns["ad_limits"].execute(
                """
                SELECT * FROM ad_limits
                WHERE scope_id = ? AND ad_id = ? AND reported_on <= ? AND effective_on <= ?
                ORDER BY effective_on, reported_on, limit_id
                """,
                (scope_id, ad_id, as_of, as_of),
            ).fetchall()
        else:
            rows = self._conns["ad_limits"].execute(
                "SELECT * FROM ad_limits WHERE scope_id = ? AND ad_id = ? ORDER BY effective_on, reported_on, limit_id",
                (scope_id, ad_id),
            ).fetchall()
        return [dict(r) for r in rows]

    def get_all_ad_limits_for_scope(self, scope_id: str, as_of: str | None = None) -> list[dict[str, Any]]:
        if as_of:
            rows = self._conns["ad_limits"].execute(
                """
                SELECT * FROM ad_limits
                WHERE scope_id = ? AND reported_on <= ? AND effective_on <= ?
                ORDER BY effective_on, reported_on, limit_id
                """,
                (scope_id, as_of, as_of),
            ).fetchall()
        else:
            rows = self._conns["ad_limits"].execute(
                "SELECT * FROM ad_limits WHERE scope_id = ? ORDER BY effective_on, reported_on, limit_id",
                (scope_id,),
            ).fetchall()
        return [dict(r) for r in rows]

    def get_ab_tests_for_delivery(self, delivery_id: str, as_of: str | None = None) -> list[dict[str, Any]]:
        if as_of:
            rows = self._conns["ab_tests"].execute(
                "SELECT * FROM ab_tests WHERE delivery_id = ? AND reported_on <= ? ORDER BY comparison_id, arm_id",
                (delivery_id, as_of),
            ).fetchall()
        else:
            rows = self._conns["ab_tests"].execute(
                "SELECT * FROM ab_tests WHERE delivery_id = ? ORDER BY comparison_id, arm_id",
                (delivery_id,),
            ).fetchall()
        return [dict(r) for r in rows]

    def get_ab_test_arms(self, comparison_id: str, as_of: str | None = None) -> list[dict[str, Any]]:
        if as_of:
            rows = self._conns["ab_tests"].execute(
                "SELECT * FROM ab_tests WHERE comparison_id = ? AND reported_on <= ? ORDER BY arm_id, delivery_id",
                (comparison_id, as_of),
            ).fetchall()
        else:
            rows = self._conns["ab_tests"].execute(
                "SELECT * FROM ab_tests WHERE comparison_id = ? ORDER BY arm_id, delivery_id",
                (comparison_id,),
            ).fetchall()
        return [dict(r) for r in rows]

    def get_video_segments(self, delivery_id: str, as_of: str | None = None) -> list[dict[str, Any]]:
        if as_of:
            rows = self._conns["video_segment_metrics"].execute(
                """
                SELECT * FROM video_segment_metrics
                WHERE delivery_id = ? AND reported_on <= ?
                ORDER BY segment_start_ms, segment_end_ms
                """,
                (delivery_id, as_of),
            ).fetchall()
        else:
            rows = self._conns["video_segment_metrics"].execute(
                "SELECT * FROM video_segment_metrics WHERE delivery_id = ? ORDER BY segment_start_ms, segment_end_ms",
                (delivery_id,),
            ).fetchall()
        return [dict(r) for r in rows]
