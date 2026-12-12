"""Deterministic verification helpers for cutoff reports, metrics, caps, and test feasibility."""

from __future__ import annotations

import math
import re
from datetime import date, timedelta
from typing import Any


def is_operational_definition(measurement_definition: str | None) -> bool:
    """Return True if an outcome report is an operational/provisional export rather than signed reconciliation."""
    if not measurement_definition:
        return False
    low = measurement_definition.lower()
    return low.startswith("operational dashboard export") or "provisional browser-session" in low


def check_secondary_limit(rate_pct: float | None, operator: str, limit_pct: float) -> bool | None:
    if rate_pct is None:
        return None
    if operator == "<=":
        return rate_pct <= limit_pct + 1e-9
    if operator == "<":
        return rate_pct < limit_pct - 1e-9
    if operator == ">=":
        return rate_pct >= limit_pct - 1e-9
    if operator == ">":
        return rate_pct > limit_pct + 1e-9
    raise ValueError(f"Unsupported operator: {operator}")


def resolve_outcome_at_cutoff(
    outcomes: list[dict[str, Any]],
    success_event: str,
    as_of: str,
) -> dict[str, Any]:
    """Select the authoritative outcome report for success_event visible on or before as_of."""
    matching = [
        o for o in outcomes
        if o["stage"] == "outcome"
        and o["event"] == success_event
        and o["reported_on"] <= as_of
        and not is_operational_definition(o.get("measurement_definition"))
    ]
    operational = [
        o for o in outcomes
        if o["stage"] == "outcome"
        and o["event"] == success_event
        and o["reported_on"] <= as_of
        and is_operational_definition(o.get("measurement_definition"))
    ]
    if not matching:
        return {
            "report": None,
            "count": None,
            "status": "unavailable",
            "settles_on": None,
            "operational_reports": operational,
        }
    matching.sort(key=lambda r: (r["reported_on"], int(r["report_id"].split("_")[-1]) if "_" in r["report_id"] else 0))
    latest = matching[-1]
    if latest["count"] is None:
        return {
            "report": latest,
            "count": None,
            "status": "pending",
            "settles_on": latest.get("settles_on"),
            "operational_reports": operational,
        }
    return {
        "report": latest,
        "count": int(latest["count"]),
        "status": "confirmed",
        "settles_on": None,
        "operational_reports": operational,
    }


def resolve_secondary_at_cutoff(
    secondary_reports: list[dict[str, Any]],
    metric_name: str,
    operator: str,
    limit_pct: float,
    as_of: str,
) -> dict[str, Any]:
    """Select the authoritative secondary report for metric_name visible on or before as_of."""
    matching = [
        s for s in secondary_reports
        if s["metric"] == metric_name and s["reported_on"] <= as_of
    ]
    if not matching:
        return {
            "report": None,
            "value": None,
            "numerator": None,
            "denominator": None,
            "status": "unavailable",
            "meets_limit": None,
            "settles_on": None,
        }
    matching.sort(key=lambda r: (r["reported_on"], int(r["report_id"].split("_")[-1]) if "_" in r["report_id"] else 0))
    latest = matching[-1]
    num = latest["numerator"]
    den = latest["denominator"]
    if num is None or den is None or den == 0:
        return {
            "report": latest,
            "value": None,
            "numerator": num,
            "denominator": den,
            "status": "pending" if num is None else "unavailable",
            "meets_limit": None,
            "settles_on": latest.get("settles_on"),
        }
    exact_pct = 100.0 * num / den
    rounded_pct = round(exact_pct, 2)
    meets = check_secondary_limit(exact_pct, operator, limit_pct)
    return {
        "report": latest,
        "value": rounded_pct,
        "exact_value": exact_pct,
        "numerator": int(num),
        "denominator": int(den),
        "status": "confirmed",
        "meets_limit": meets,
        "settles_on": None,
    }


def resolve_ad_limit_at_cutoff(
    ad_limits: list[dict[str, Any]],
    as_of: str,
) -> dict[str, Any] | None:
    """Return the latest active ad_limit where reported_on <= as_of and effective_on <= as_of."""
    active = [
        lim for lim in ad_limits
        if lim["reported_on"] <= as_of and lim["effective_on"] <= as_of
    ]
    if not active:
        return None
    active.sort(
        key=lambda r: (
            r["effective_on"],
            r["reported_on"],
            int(r["limit_id"].split("_")[-1]) if "_" in r["limit_id"] else 0,
        )
    )
    return active[-1]


def parse_shared_cap(question: str, as_of: str) -> dict[str, Any] | None:
    """Extract shared cap across multiple ads effective on or before as_of, if stated."""
    m_ads = re.search(r"shared cap covers (ad_\d+)\s+and\s+(ad_\d+)\s+together", question)
    if not m_ads:
        return None
    ads = [m_ads.group(1), m_ads.group(2)]
    dated_caps = re.findall(
        r"effective on (\d{4}-\d{2}-\d{2})\s+(?:was|is)\s+\$(\d+(?:\.\d+)?)",
        question,
    )
    active = [(d, float(v)) for d, v in dated_caps if d <= as_of]
    if not active:
        return None
    active.sort(key=lambda x: x[0])
    eff_date, cap_val = active[-1]
    return {"ads": ads, "cap_usd": cap_val, "effective_on": eff_date}


def parse_signed_unit_contributions(question: str) -> dict[str, float]:
    """Extract per-ad signed contribution terms stated directly in the question text."""
    # Pattern: "$22 per qualifying unit for ad_09 and $25 for ad_11"
    out: dict[str, float] = {}
    for m in re.finditer(r"\$(\d+(?:\.\d+)?)\s+(?:per qualifying unit\s+)?for\s+(ad_\d+)", question):
        out[m.group(2)] = float(m.group(1))
    return out


def parse_min_outcomes_threshold(question: str) -> int | None:
    m = re.search(r"Require at least (\d+) confirmed outcomes before funding", question)
    return int(m.group(1)) if m else None


def parse_adjudicated_cohort_rule(question: str) -> dict[str, Any] | None:
    """Parse fixed cohort adjudication rules (e.g., case_642/case_643)."""
    if "best- and worst-case rates" not in question:
        return None
    m_tot = re.search(r"fixed (\d+)-checkout cohort:\s*(\d+)\s+have been adjudicated and\s+(?:two|(\d+))\s+are unresolved", question)
    m_mis = re.search(r"records\s+(\d+)\s+misroutes? among the\s+(\d+)\s+adjudicated", question)
    if not m_tot or not m_mis:
        return None
    total = int(m_tot.group(1))
    adjudicated = int(m_tot.group(2))
    unresolved = total - adjudicated
    misroutes = int(m_mis.group(1))
    best_pct = round(100.0 * misroutes / total, 2)
    worst_pct = round(100.0 * (misroutes + unresolved) / total, 2)
    return {
        "total": total,
        "adjudicated": adjudicated,
        "unresolved": unresolved,
        "adjudicated_misroutes": misroutes,
        "best_case_pct": best_pct,
        "worst_case_pct": worst_pct,
    }


def parse_month_day_date(text: str, default_year: int) -> date | None:
    months = {
        "january": 1, "jan": 1, "february": 2, "feb": 2, "march": 3, "mar": 3,
        "april": 4, "apr": 4, "may": 5, "june": 6, "jun": 6, "july": 7, "jul": 7,
        "august": 8, "aug": 8, "september": 9, "sep": 9, "october": 10, "oct": 10,
        "november": 11, "nov": 11, "december": 12, "dec": 12,
    }
    m_iso = re.search(r"(\d{4}-\d{2}-\d{2})", text)
    if m_iso:
        return date.fromisoformat(m_iso.group(1))
    m_md = re.search(
        r"\b(January|February|March|April|May|June|July|August|September|October|November|December)\s+(\d{1,2})\b",
        text,
        re.IGNORECASE,
    )
    if m_md:
        return date(default_year, months[m_md.group(1).lower()], int(m_md.group(2)))
    return None


def evaluate_test_feasibility(
    question: str,
    ad_limit_reasons: list[str],
    available_budget_usd: float,
    as_of: str,
) -> dict[str, Any] | None:
    """Compute test estimated_cost_usd, fits_budget, and fits_deadline when specified in question or ad_limits."""
    combined = question + "\n" + "\n".join(ad_limit_reasons)
    year = int(as_of[:4])
    word_num = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5}

    # Check dual-slot specification (e.g., Standard vs Accelerated in case_433, case_459)
    m_std = re.search(
        r"Standard costs \$(\d+(?:\.\d+)?)\s+total,\s+needs\s+(\d+)\s+assigned users per arm,\s+has\s+(\d+)\s+available per arm(?:\s+in total)?,\s+and delivers\s+(\d+)\s+per arm per day",
        combined,
    )
    m_acc = re.search(
        r"Accelerated costs \$(\d+(?:\.\d+)?)\s+total,\s+needs\s+(\d+)\s+per arm,\s+can deliver\s+(\d+)\s+per arm per day,\s+and has\s+(\d+)\s+approved unique users per arm",
        combined,
    )
    if m_std and m_acc:
        m_start = re.search(r"Start\s+([A-Za-z]+\s+\d{1,2}|\d{4}-\d{2}-\d{2})", combined)
        m_rev_dual = re.search(r"allow\s+(two|three|one|\d+)\s+more\s+days?\s+after delivery", combined, re.IGNORECASE)
        m_tgt = re.search(r"(?:by|by the)\s+([A-Za-z]+\s+\d{1,2}|\d{4}-\d{2}-\d{2})(?:\s+readout)?", question)
        start_dt = parse_month_day_date(m_start.group(1), year) if m_start else None
        target_dt = parse_month_day_date(m_tgt.group(1), year) if m_tgt else None
        rev_raw = m_rev_dual.group(1).lower() if m_rev_dual else "2"
        rev_days = word_num.get(rev_raw, int(rev_raw) if rev_raw.isdigit() else 2)

        slots = []
        for slot_name, cost, needed, avail, daily in [
            ("Standard", float(m_std.group(1)), int(m_std.group(2)), int(m_std.group(3)), int(m_std.group(4))),
            ("Accelerated", float(m_acc.group(1)), int(m_acc.group(2)), int(m_acc.group(4)), int(m_acc.group(3))),
        ]:
            deliv_days = math.ceil(needed / daily) if daily > 0 else 999
            settle_dt = (start_dt + timedelta(days=deliv_days + rev_days)) if start_dt else None
            fits_budget = available_budget_usd + 1e-9 >= cost
            sample_fits = needed <= avail
            fits_deadline = sample_fits and (target_dt is None or (settle_dt is not None and settle_dt <= target_dt))
            slots.append({
                "slot": slot_name,
                "estimated_cost_usd": cost,
                "needed_per_arm": needed,
                "available_per_arm": avail,
                "daily_per_arm": daily,
                "delivery_days": deliv_days,
                "review_days": rev_days,
                "result_date": settle_dt.isoformat() if settle_dt else None,
                "fits_budget": fits_budget,
                "sample_fits": sample_fits,
                "fits_deadline": fits_deadline,
                "feasible": fits_budget and fits_deadline,
            })
        feasible_slots = [s for s in slots if s["feasible"]]
        chosen = max(feasible_slots, key=lambda s: s["needed_per_arm"]) if feasible_slots else slots[1]
        return {
            "selected_slot": chosen["slot"] if feasible_slots else None,
            "estimated_cost_usd": chosen["estimated_cost_usd"],
            "available_for_test_usd": round(available_budget_usd, 2),
            "fits_budget": any(s["fits_budget"] for s in slots) if not feasible_slots else chosen["fits_budget"],
            "fits_deadline": bool(feasible_slots),
            "result_date": chosen["result_date"],
            "target_deadline": target_dt.isoformat() if target_dt else None,
            "needed_per_arm": chosen["needed_per_arm"],
            "available_per_arm": chosen["available_per_arm"],
            "slot_options": slots,
        }

    # Check if test pricing exists in question or ad_limit reason
    media_per_arm = None
    setup_fee = 0.0

    m_q_arm = re.search(r"at least \$(\d+(?:\.\d+)?)\s+of media per arm", question)
    m_q_fixed = re.search(r"at \$(\d+(?:\.\d+)?)\s+of media for each arm", question)
    m_q_min = re.search(r"against the \$(\d+(?:\.\d+)?)-per-arm minimum", question)
    m_l_arm = re.search(r"(?:agreed media floor is|Media is)\s+\$(\d+(?:\.\d+)?)\s+(?:for each arm|per arm)", combined)

    if m_q_arm:
        media_per_arm = float(m_q_arm.group(1))
    elif m_q_fixed:
        media_per_arm = float(m_q_fixed.group(1))
    elif m_q_min:
        media_per_arm = float(m_q_min.group(1))
    elif m_l_arm:
        media_per_arm = float(m_l_arm.group(1))

    m_setup = re.search(r"one-time \$(\d+(?:\.\d+)?)\s+setup fee", combined)
    m_setup2 = re.search(r"experiment readout setup is \$(\d+(?:\.\d+)?)\s+once", combined)
    if m_setup:
        setup_fee = float(m_setup.group(1))
    elif m_setup2:
        setup_fee = float(m_setup2.group(1))

    if media_per_arm is None:
        return None

    est_cost = round(2.0 * media_per_arm + setup_fee, 2)
    fits_budget = available_budget_usd + 1e-9 >= est_cost

    out: dict[str, Any] = {
        "media_per_arm_usd": media_per_arm,
        "setup_fee_usd": setup_fee,
        "estimated_cost_usd": est_cost,
        "available_for_test_usd": round(available_budget_usd, 2),
        "fits_budget": fits_budget,
    }

    # Check timing / deadline if present
    start_dt = None
    for pat in [
        r"test slot is ([A-Za-z]+\s+\d{1,2}|\d{4}-\d{2}-\d{2})",
        r"clearance for the new overlay begins ([A-Za-z]+\s+\d{1,2}|\d{4}-\d{2}-\d{2})",
    ]:
        m_st = re.search(pat, combined)
        if m_st:
            start_dt = parse_month_day_date(m_st.group(1), year)
            if start_dt:
                break

    m_cap = re.search(
        r"(?:Each arm must book|The slot takes)\s+(\d+)\s+(?:distinct|unique)\s+eligible\s+\w+\s+per arm,\s+with\s+(\d+)\s+available per arm(?:\s+in total)?\s+and\s+(?:room to assign\s+)?(\d+)\s+(?:assigned\s+)?per arm\s+(?:per|each)\s+day",
        combined,
    )
    m_rev = re.search(r"Allow\s+(two|three|one|\d+)\s+days?\s+after delivery", combined, re.IGNORECASE)
    if start_dt and m_cap and m_rev:
        needed = int(m_cap.group(1))
        avail = int(m_cap.group(2))
        daily = int(m_cap.group(3))
        rev_raw = m_rev.group(1).lower()
        rev_days = word_num.get(rev_raw, int(rev_raw) if rev_raw.isdigit() else 2)
        deliv_days = math.ceil(needed / daily) if daily > 0 else 999
        settle_dt = start_dt + timedelta(days=deliv_days + rev_days)

        # Target report deadline from question ("report by January 31", "settle by December 13", "by the February 25 readout")
        target_dt = None
        m_tgt = re.search(
            r"(?:report by|settle by|result by|by that review|by the)\s+([A-Za-z]+\s+\d{1,2}|\d{4}-\d{2}-\d{2})",
            question,
        )
        if m_tgt:
            target_dt = parse_month_day_date(m_tgt.group(1), year)
        if target_dt is None:
            m_tgt2 = re.search(r"review is on ([A-Za-z]+\s+\d{1,2})", question)
            if m_tgt2:
                target_dt = parse_month_day_date(m_tgt2.group(1), year)

        sample_fits = needed <= avail
        fits_deadline = sample_fits and (target_dt is None or settle_dt <= target_dt)
        out.update(
            {
                "start_date": start_dt.isoformat(),
                "needed_per_arm": needed,
                "available_per_arm": avail,
                "daily_per_arm": daily,
                "delivery_days": deliv_days,
                "review_days": rev_days,
                "result_date": settle_dt.isoformat(),
                "target_deadline": target_dt.isoformat() if target_dt else None,
                "fits_deadline": fits_deadline,
            }
        )

    return out
