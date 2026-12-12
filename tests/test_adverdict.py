"""Automated unit and integration tests for AdVerdict Engine."""

from __future__ import annotations

import csv
import json
import sys
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
CODE_DIR = REPO_ROOT / "code"
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from agent.planner import generate_plan_row
from config import DATASET_DIR, EVAL_DIR, OUTPUT_CSV_PATH
from engine.analyzer import analyze_case
from evaluation.main import evaluate_case_row
from tools.db import DatasetRepository
from tools.media import MediaInspector
from tools.verifier import (
    resolve_ad_limit_at_cutoff,
    resolve_outcome_at_cutoff,
    resolve_secondary_at_cutoff,
)


class AdVerdictEngineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.repo = DatasetRepository(DATASET_DIR)
        cls.media = MediaInspector(DATASET_DIR)
        cls.scored_reqs = {
            r["case_id"]: r for r in cls.repo.load_requests("marketing_requests.csv")
        }
        cls.sample_reqs = cls.repo.load_requests("sample_marketing_requests.csv")
        with (DATASET_DIR / "sample_output.csv").open("r", encoding="utf-8") as f:
            cls.sample_expected = {r["case_id"]: r for r in csv.DictReader(f)}

    @classmethod
    def tearDownClass(cls) -> None:
        cls.repo.close()

    def _plan_case(self, case_id: str) -> tuple[dict, dict]:
        req = self.scored_reqs[case_id]
        analysis = analyze_case(req, self.repo, self.media)
        row, _ = generate_plan_row(req, analysis, llm=None)
        return analysis, row

    def test_cutoff_snapshot_ignores_post_as_of_rows(self) -> None:
        outcomes = [
            {
                "report_id": "outcome-report_1",
                "reported_on": "2026-05-01",
                "stage": "outcome",
                "event": "purchase",
                "count": 10,
                "measurement_definition": "Signed invoice reconciliation",
            },
            {
                "report_id": "outcome-report_2",
                "reported_on": "2026-05-03",
                "stage": "outcome",
                "event": "purchase",
                "count": 42,
                "measurement_definition": "Operational dashboard export (unverified)",
            },
            {
                "report_id": "outcome-report_3",
                "reported_on": "2026-05-10",
                "stage": "outcome",
                "event": "purchase",
                "count": 99,
                "measurement_definition": "Signed invoice reconciliation",
            },
        ]
        res = resolve_outcome_at_cutoff(outcomes, "purchase", "2026-05-05")
        self.assertEqual(res["status"], "confirmed")
        self.assertEqual(res["count"], 10)
        self.assertEqual(len(res["operational_reports"]), 1)

        sec_rows = [
            {
                "report_id": "sec_1",
                "reported_on": "2026-05-02",
                "metric": "return_rate",
                "numerator": None,
                "denominator": None,
                "settles_on": "2026-05-09",
            },
            {
                "report_id": "sec_2",
                "reported_on": "2026-05-09",
                "metric": "return_rate",
                "numerator": 1,
                "denominator": 20,
                "settles_on": None,
            },
        ]
        sres = resolve_secondary_at_cutoff(sec_rows, "return_rate", "<=", 10.0, "2026-05-05")
        self.assertEqual(sres["status"], "pending")
        self.assertIsNone(sres["meets_limit"])

        limits = [
            {"limit_id": "l1", "effective_on": "2026-05-01", "reported_on": "2026-05-01", "max_spend_usd": 100.0},
            {"limit_id": "l2", "effective_on": "2026-05-08", "reported_on": "2026-05-08", "max_spend_usd": 50.0},
        ]
        lim = resolve_ad_limit_at_cutoff(limits, "2026-05-05")
        self.assertEqual(lim["limit_id"], "l1")

    def test_creative_video_and_ocr_clearance_cases(self) -> None:
        expected_winners = {
            "case_237": "ad_23",   # Cadbury silent graphic cut (shushing-santa)
            "case_614": "ad_21",   # Cadbury live postal booth (jeff)
            "case_71": "ad_200",   # JBL forward-facing outdoor running opener (400-4400ms)
            "case_192": "ad_201",  # JBL side-on moving fit clip (31700-35800ms)
            "case_78": "ad_219",   # Nike white SKU visual
            "case_588": "ad_218",  # Nike black SKU visual
            "case_93": "ad_214",   # Apple dark device hero despite filename
            "case_454": "ad_215",  # Apple white/silver device hero despite filename
            "case_241": "ad_211",  # Postman general engineering PDF cover
            "case_579": "ad_210",  # Postman Financial Services PDF cover
        }
        for cid, winner_ad in expected_winners.items():
            _, row = self._plan_case(cid)
            allocs = json.loads(row["allocations_json"])
            self.assertEqual(
                [a["ad_variant_id"] for a in allocs],
                [winner_ad],
                msg=f"Unexpected winner for {cid}: {allocs}",
            )

    def test_dual_slot_ab_feasibility(self) -> None:
        _, feasible_row = self._plan_case("case_433")
        cmp_feasible = json.loads(feasible_row["comparisons_json"])[-1]
        self.assertEqual(cmp_feasible["selected_slot"], "Accelerated")
        self.assertEqual(cmp_feasible["estimated_cost_usd"], 22.0)
        self.assertTrue(cmp_feasible["fits_budget"])
        self.assertTrue(cmp_feasible["fits_deadline"])
        self.assertEqual(cmp_feasible["result_date"], "2026-02-25")

        _, blocked_row = self._plan_case("case_459")
        cmp_blocked = json.loads(blocked_row["comparisons_json"])[-1]
        self.assertIsNone(cmp_blocked["selected_slot"])
        self.assertTrue(cmp_blocked["fits_budget"])
        self.assertFalse(cmp_blocked["fits_deadline"])

    def test_all_sample_requests_match_ground_truth(self) -> None:
        self.assertEqual(len(self.sample_reqs), 37)
        for req in self.sample_reqs:
            cid = req["case_id"]
            analysis = analyze_case(req, self.repo, self.media)
            row, _ = generate_plan_row(req, analysis, llm=None)
            exp = self.sample_expected[cid]

            got_alloc = {
                (a["ad_variant_id"], a["scope"]["scope_id"], float(a["allocation_usd"]))
                for a in json.loads(row["allocations_json"])
            }
            exp_alloc = {
                (a["ad_variant_id"], a["scope"]["scope_id"], float(a["allocation_usd"]))
                for a in json.loads(exp["allocations_json"])
            }
            self.assertEqual(got_alloc, exp_alloc, msg=f"Allocation mismatch on {cid}")
            self.assertEqual(
                float(row["unallocated_budget_usd"]),
                float(exp["unallocated_budget_usd"]),
                msg=f"Unallocated budget mismatch on {cid}",
            )

            got_dm = {
                (d["ad_variant_id"], d["scope"]["scope_id"]): (
                    d["primary"].get("value"),
                    d["primary"].get("status"),
                    d["secondary"].get("value"),
                    d["secondary"].get("meets_limit"),
                )
                for d in json.loads(row["decision_metrics_json"])
            }
            exp_dm = {
                (d["ad_variant_id"], d["scope"]["scope_id"]): (
                    d["primary"].get("value"),
                    d["primary"].get("status"),
                    d["secondary"].get("value"),
                    d["secondary"].get("meets_limit"),
                )
                for d in json.loads(exp["decision_metrics_json"])
            }
            self.assertEqual(got_dm, exp_dm, msg=f"Decision metrics mismatch on {cid}")

            verdict = evaluate_case_row(req, row, self.repo, media_inspector=self.media)
            self.assertEqual(verdict["verdict"], "PASS", msg=f"Eval failed on {cid}: {verdict['reason']}")

    def test_scored_output_and_eval_report_integrity(self) -> None:
        raw = OUTPUT_CSV_PATH.read_bytes()
        self.assertFalse(raw.startswith(b"\xef\xbb\xbf"))
        self.assertNotIn(b"\r\n", raw)

        with OUTPUT_CSV_PATH.open("r", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(rows), 500)
        for row in rows:
            for col in (
                "allocations_json",
                "decision_metrics_json",
                "creative_recommendations_json",
                "comparisons_json",
                "evidence_refs_json",
            ):
                parsed = json.loads(row[col])
                self.assertIsInstance(parsed, list)
                self.assertNotIn("\n", row[col])
            float(row["unallocated_budget_usd"])
            self.assertTrue(row["rationale"].strip())

        eval_text = (EVAL_DIR / "evaluation.md").read_text(encoding="utf-8")
        self.assertEqual(eval_text.count("| PASS |"), 500)
        self.assertEqual(eval_text.count("| FAIL |"), 0)


if __name__ == "__main__":
    unittest.main()
