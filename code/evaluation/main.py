"""Independent evaluator for all scored and sample cases, generating evaluation/evaluation.md."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any

CODE_DIR = Path(__file__).resolve().parent.parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from config import EVAL_DIR, OUTPUT_CSV_PATH
from engine.analyzer import _check_creative_and_placement_rules
from tools.db import DatasetRepository
from tools.media import MediaInspector
from tools.verifier import resolve_ad_limit_at_cutoff, resolve_outcome_at_cutoff, resolve_secondary_at_cutoff


def evaluate_case_row(
    req: dict[str, str],
    out_row: dict[str, str],
    repo: DatasetRepository,
    media_inspector: MediaInspector | None = None,
) -> dict[str, Any]:
    """Verify Evidence, Reasoning, and Decision invariants for a single output row."""
    cid = req["case_id"]
    as_of = req["as_of"]
    budget = float(req["budget_usd"])
    failures: list[str] = []
    checks: list[str] = []

    # Parse JSON columns
    try:
        allocs = json.loads(out_row["allocations_json"])
        dmetrics = json.loads(out_row["decision_metrics_json"])
        crecs = json.loads(out_row["creative_recommendations_json"])
        cmps = json.loads(out_row["comparisons_json"])
        evrefs = json.loads(out_row["evidence_refs_json"])
        unalloc = float(out_row["unallocated_budget_usd"])
        for name, val in [("allocations_json", allocs), ("decision_metrics_json", dmetrics), ("creative_recommendations_json", crecs), ("comparisons_json", cmps), ("evidence_refs_json", evrefs)]:
            if not isinstance(val, list):
                failures.append(f"{name} is not a JSON list.")
    except Exception as exc:
        return {"case_id": cid, "verdict": "FAIL", "checks": [], "reason": f"Invalid JSON/numeric format: {exc}"}

    # 1. Evidence checks: cutoff compliance & scope/report validity
    scopes = {s["scope_id"]: s for s in repo.get_case_scopes(cid)}
    ev_ids = {e.get("source_id") for e in evrefs if isinstance(e, dict)}
    if cid not in ev_ids:
        failures.append("Missing case_id in evidence_refs_json.")
    else:
        checks.append("case_id cited")

    # Verify cited outcome/secondary/ad_limit IDs do not leak post-as_of data
    for sid in ev_ids:
        if not isinstance(sid, str):
            continue
        if sid.startswith("outcome-report_"):
            row = repo._conns["outcome_reports"].execute("SELECT reported_on FROM outcome_reports WHERE report_id=?", (sid,)).fetchone()
            if row and row["reported_on"] > as_of:
                failures.append(f"Evidence leak: {sid} reported_on={row['reported_on']} > as_of={as_of}.")
        elif sid.startswith("secondary-report_"):
            row = repo._conns["secondary_reports"].execute("SELECT reported_on FROM secondary_reports WHERE report_id=?", (sid,)).fetchone()
            if row and row["reported_on"] > as_of:
                failures.append(f"Evidence leak: {sid} reported_on={row['reported_on']} > as_of={as_of}.")
        elif sid.startswith("ad-limit_"):
            row = repo._conns["ad_limits"].execute("SELECT reported_on, effective_on FROM ad_limits WHERE limit_id=?", (sid,)).fetchone()
            if row and (row["reported_on"] > as_of or row["effective_on"] > as_of):
                failures.append(f"Evidence leak: {sid} effective/reported after as_of={as_of}.")
    checks.append("cutoff compliance verified")

    # 2. Reasoning checks: decision_metrics match SQLite counts & secondary operator
    dm_lookup: dict[tuple[str, str], dict[str, Any]] = {}
    for dm in dmetrics:
        aid = dm.get("ad_variant_id")
        sid = (dm.get("scope") or {}).get("scope_id")
        if aid and sid:
            dm_lookup[(aid, sid)] = dm

    for sid, sc in scopes.items():
        if sc["eligible"] != 1:
            continue
        for deliv in repo.get_deliveries_for_scope(sid):
            aid = deliv["ad_id"]
            dm = dm_lookup.get((aid, sid))
            if dm is None:
                failures.append(f"Missing decision_metrics entry for eligible ({aid}, {sid}).")
                continue
            ores = resolve_outcome_at_cutoff(repo.get_outcomes(deliv["delivery_id"], as_of), req["success_event"], as_of)
            sres = resolve_secondary_at_cutoff(
                repo.get_secondary_reports(deliv["delivery_id"], as_of),
                req["secondary_metric"],
                req["secondary_operator"],
                float(req["secondary_limit_pct"]),
                as_of,
            )
            if dm.get("primary", {}).get("status") != ores["status"]:
                failures.append(f"Primary status mismatch for ({aid}, {sid}): got {dm.get('primary', {}).get('status')}, expected {ores['status']}.")
            if dm.get("secondary", {}).get("status") != sres["status"]:
                failures.append(f"Secondary status mismatch for ({aid}, {sid}): got {dm.get('secondary', {}).get('status')}, expected {sres['status']}.")
    checks.append("decision metrics verified against cutoff snapshots")

    # 3. Decision checks: budget, scope eligibility, scope caps, ad caps, secondary limit compliance
    total_alloc = 0.0
    scope_alloc: dict[str, float] = {}
    for a in allocs:
        aid = a.get("ad_variant_id")
        sid = (a.get("scope") or {}).get("scope_id")
        amt = float(a.get("allocation_usd", 0))
        if amt <= 0:
            failures.append(f"Non-positive allocation {amt} for ({aid}, {sid}).")
        total_alloc += amt
        scope_alloc[sid] = scope_alloc.get(sid, 0.0) + amt

        sc = scopes.get(sid)
        if not sc or sc["eligible"] != 1:
            failures.append(f"Allocated to ineligible or unknown scope {sid}.")
        elif sc["max_spend_usd"] is not None and scope_alloc[sid] > float(sc["max_spend_usd"]) + 1e-6:
            failures.append(f"Scope cap exceeded for {sid}: {scope_alloc[sid]} > {sc['max_spend_usd']}.")

        ad_lim = resolve_ad_limit_at_cutoff(repo.get_ad_limits(sid, aid, as_of=None), as_of)
        if ad_lim is not None:
            lim_cap = float(ad_lim["max_spend_usd"]) if ad_lim["max_spend_usd"] is not None else (0.0 if ad_lim["remaining_capacity"] == 0 else float("inf"))
            if amt > lim_cap + 1e-6:
                failures.append(f"Ad limit exceeded for ({aid}, {sid}): {amt} > {lim_cap}.")

        dm = dm_lookup.get((aid, sid))
        if dm:
            sec = dm.get("secondary", {})
            # Allow pending only when explicitly overridden by worst-case adjudicated rule
            if sec.get("meets_limit") is False:
                failures.append(f"Allocated to ({aid}, {sid}) despite failing secondary limit.")

        if media_inspector is not None:
            ad_row = repo.get_ad(aid)
            deliv_match = next((d for d in repo.get_deliveries_for_scope(sid) if d["ad_id"] == aid), None)
            vsegs = repo.get_video_segments(deliv_match["delivery_id"]) if deliv_match else []
            first_m = ad_row["media_path"].splitlines()[0].strip() if ad_row and ad_row.get("media_path") else ""
            minfo = media_inspector.inspect_media(first_m) if first_m else {"visible_text": "", "visual_details": ""}
            lim_reason = ad_lim["reason"] if ad_lim else None
            c_ok, c_reasons = _check_creative_and_placement_rules(req["question"], ad_row or {}, minfo, lim_reason, vsegs)
            if not c_ok:
                failures.append(f"Allocated to ({aid}, {sid}) violating creative/placement rules: {'; '.join(c_reasons)}")

    checks.append("creative and placement clearance verified")

    for cmp in cmps:
        if not isinstance(cmp, dict) or cmp.get("status") not in {"analyzed", "proposed"}:
            failures.append("Invalid entry in comparisons_json.")
            break
    for cr in crecs:
        if not isinstance(cr, dict) or not cr.get("proposed_change"):
            failures.append("Invalid entry in creative_recommendations_json.")
            break

    if abs((total_alloc + unalloc) - budget) > 1e-4:
        failures.append(f"Budget mismatch: allocated ({total_alloc}) + unallocated ({unalloc}) != budget ({budget}).")
    else:
        checks.append("budget & caps reconciled")

    if not out_row.get("rationale", "").strip():
        failures.append("Empty rationale.")

    verdict = "PASS" if not failures else "FAIL"
    reason = "All evidence, cutoff, metric, cap, and budget checks passed." if verdict == "PASS" else "; ".join(failures)
    return {"case_id": cid, "verdict": verdict, "checks": checks, "reason": reason}


def run_evaluation(
    requests_file: str = "marketing_requests.csv",
    predictions_path: Path = OUTPUT_CSV_PATH,
    report_path: Path = EVAL_DIR / "evaluation.md",
) -> tuple[int, int]:
    """Run evaluator across all predictions and write evaluation/evaluation.md."""
    repo = DatasetRepository()
    media = MediaInspector()
    try:
        requests = repo.load_requests(requests_file)
        with predictions_path.open("r", encoding="utf-8", newline="") as f:
            preds = {r["case_id"]: r for r in csv.DictReader(f)}

        results = []
        passed = 0
        for req in requests:
            cid = req["case_id"]
            if cid not in preds:
                results.append({"case_id": cid, "verdict": "FAIL", "checks": [], "reason": "Missing prediction row."})
                continue
            res = evaluate_case_row(req, preds[cid], repo, media_inspector=media)
            if res["verdict"] == "PASS":
                passed += 1
            results.append(res)

        lines = [
            "# Agent Evaluation Report",
            "",
            f"- **Requests Evaluated:** {len(requests)}",
            f"- **Passed:** {passed}",
            f"- **Failed:** {len(requests) - passed}",
            f"- **Pass Rate:** {100.0 * passed / max(1, len(requests)):.2f}%",
            "",
            "## Per-Case Verdicts",
            "",
            "| case_id | Verdict | Checks | Reason |",
            "| --- | --- | --- | --- |",
        ]
        for r in results:
            chk_str = ", ".join(r["checks"]) if r["checks"] else "-"
            reason_clean = r["reason"].replace("|", "/").replace("\n", " ")
            lines.append(f"| {r['case_id']} | {r['verdict']} | {chk_str} | {reason_clean} |")
        lines.append("")

        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text("\n".join(lines), encoding="utf-8")
        return passed, len(requests)
    finally:
        repo.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate generated campaign plans.")
    parser.add_argument("--requests", default="marketing_requests.csv")
    parser.add_argument("--predictions", default=str(OUTPUT_CSV_PATH))
    parser.add_argument("--report", default=str(EVAL_DIR / "evaluation.md"))
    args = parser.parse_args()
    p, tot = run_evaluation(args.requests, Path(args.predictions), Path(args.report))
    print(f"Evaluation complete: {p}/{tot} PASSED -> {args.report}")
