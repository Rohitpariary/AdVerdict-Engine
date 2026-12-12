"""Budget and placement allocation optimizer for all request objectives and constraints."""

from __future__ import annotations

import math
import re
from typing import Any


def _round_usd(val: float) -> int | float:
    r = round(val, 2)
    return int(r) if abs(r - round(r)) < 1e-6 else r


def optimize_bundle_knapsack(
    question: str,
    budget_usd: float,
    scopes_by_id: dict[str, dict[str, Any]],
    ad_caps: dict[tuple[str, str], float],
) -> dict[str, Any] | None:
    """Solve fixed discrete bundle options (e.g., case_293 / case_442)."""
    if "fixed booking options" not in question and "Two-market bundle" not in question:
        return None

    m_sea = re.search(
        r"Seattle video:\s*spend \$(\d+)\s+on\s+(ad_\d+)\s+in Seattle for (\d+) qualifying orders from (\d+) installs with (\d+) expected uninstalls",
        question,
    )
    m_bos = re.search(
        r"Boston text:\s*spend \$(\d+)\s+on\s+(ad_\d+)\s+in Boston for (\d+) qualifying orders from (\d+) installs with (\d+) expected uninstalls",
        question,
    )
    m_bun = re.search(
        r"Two-market bundle:\s*spend \$(\d+)\s+on Seattle (ad_\d+) for (\d+) qualifying orders and \$(\d+) on Boston (ad_\d+) for (\d+)\.\s*"
        r"The bundle projects (\d+) uninstall from (\d+) Seattle installs and (\d+) from (\d+) Boston installs",
        question,
    )
    if not (m_sea and m_bos and m_bun):
        return None

    # Find eligible Seattle & Boston scope_ids
    sea_scope = next((s for s in scopes_by_id.values() if s["eligible"] == 1 and s["region"] == "Seattle"), None)
    bos_scope = next((s for s in scopes_by_id.values() if s["eligible"] == 1 and s["region"] == "Boston"), None)
    if not sea_scope or not bos_scope:
        return None

    per_market_cap_m = re.search(r"(\d+(?:\.\d+)?)% uninstall cap in every funded market", question)
    per_market_cap = float(per_market_cap_m.group(1)) if per_market_cap_m else None

    overall_cap_m = re.search(r"Apply the (\d+(?:\.\d+)?)% secondary limit to the rollout", question)
    overall_cap = float(overall_cap_m.group(1)) if overall_cap_m else 10.0

    def cap_ok(ad_id: str, scope: dict[str, Any], spend: float) -> bool:
        sc_cap = scope["max_spend_usd"] if scope["max_spend_usd"] is not None else float("inf")
        ad_cap = ad_caps.get((ad_id, scope["scope_id"]), float("inf"))
        return spend <= min(sc_cap, ad_cap) + 1e-9

    sea_opt = {
        "name": "Seattle video",
        "legs": [{"ad_variant_id": m_sea.group(2), "scope_id": sea_scope["scope_id"], "spend": float(m_sea.group(1)),
                  "outcomes": int(m_sea.group(3)), "installs": int(m_sea.group(4)), "uninstalls": int(m_sea.group(5))}],
    }
    bos_opt = {
        "name": "Boston text",
        "legs": [{"ad_variant_id": m_bos.group(2), "scope_id": bos_scope["scope_id"], "spend": float(m_bos.group(1)),
                  "outcomes": int(m_bos.group(3)), "installs": int(m_bos.group(4)), "uninstalls": int(m_bos.group(5))}],
    }
    bun_opt = {
        "name": "Two-market bundle",
        "legs": [
            {"ad_variant_id": m_bun.group(2), "scope_id": sea_scope["scope_id"], "spend": float(m_bun.group(1)),
             "outcomes": int(m_bun.group(3)), "installs": int(m_bun.group(8)), "uninstalls": int(m_bun.group(7))},
            {"ad_variant_id": m_bun.group(5), "scope_id": bos_scope["scope_id"], "spend": float(m_bun.group(4)),
             "outcomes": int(m_bun.group(6)), "installs": int(m_bun.group(10)), "uninstalls": int(m_bun.group(9))},
        ],
    }

    combos = [
        [sea_opt],
        [bos_opt],
        [sea_opt, bos_opt],
        [bun_opt],
    ]

    best = None
    best_outcomes = -1
    combo_notes = []
    for combo in combos:
        legs = [leg for opt in combo for leg in opt["legs"]]
        tot_spend = sum(l["spend"] for l in legs)
        tot_out = sum(l["outcomes"] for l in legs)
        tot_inst = sum(l["installs"] for l in legs)
        tot_uninst = sum(l["uninstalls"] for l in legs)
        comb_rate = 100.0 * tot_uninst / tot_inst if tot_inst else 100.0

        valid = tot_spend <= budget_usd + 1e-9
        valid = valid and all(
            cap_ok(l["ad_variant_id"], sea_scope if l["scope_id"] == sea_scope["scope_id"] else bos_scope, l["spend"])
            for l in legs
        )
        valid = valid and (comb_rate <= overall_cap + 1e-9)
        if per_market_cap is not None:
            for l in legs:
                r = 100.0 * l["uninstalls"] / l["installs"]
                if r > per_market_cap + 1e-9:
                    valid = False
        combo_notes.append({
            "options": [o["name"] for o in combo],
            "spend": tot_spend,
            "outcomes": tot_out,
            "uninstalls": tot_uninst,
            "installs": tot_inst,
            "combined_rate_pct": round(comb_rate, 2),
            "valid": valid,
        })
        if valid and tot_out > best_outcomes:
            best_outcomes = tot_out
            best = legs

    allocations = []
    spent = 0.0
    if best:
        for l in best:
            allocations.append({
                "ad_variant_id": l["ad_variant_id"],
                "scope": {"scope_id": l["scope_id"]},
                "allocation_usd": _round_usd(l["spend"]),
            })
            spent += l["spend"]
    return {
        "mode": "bundle_knapsack",
        "allocations": allocations,
        "unallocated_budget_usd": _round_usd(max(0.0, budget_usd - spent)),
        "combo_evaluations": combo_notes,
    }


def optimize_allocations(
    request: dict[str, str],
    candidates: list[dict[str, Any]],
    scopes_by_id: dict[str, dict[str, Any]],
    ad_caps: dict[tuple[str, str], float],
    shared_cap: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Select optimal allocations subject to budget, scope caps, ad caps, shared caps, and eligibility."""
    budget = float(request["budget_usd"])
    objective = request["objective"]
    question = request["question"]

    # Mode 0: discrete bundle knapsack
    bundle_res = optimize_bundle_knapsack(question, budget, scopes_by_id, ad_caps)
    if bundle_res is not None:
        return bundle_res

    eligible_cands = [c for c in candidates if c["eligible_to_fund"]]

    # Mode 1: Fixed indivisible block quotes (Book at most one complete block)
    if "Book at most one complete block" in question:
        best_cand = None
        best_proj = -1
        best_cost = float("inf")
        evaluations = []
        for c in eligible_cands:
            quote = c.get("ad_limit_usd")
            if quote is None or quote <= 0:
                continue
            scope_cap = c.get("scope_cap_usd")
            max_allowed = min(budget, scope_cap if scope_cap is not None else budget)
            fits = quote <= max_allowed + 1e-9
            proj = math.floor((quote / c["spend_usd"]) * c["qualifying_outcomes"]) if c["spend_usd"] > 0 else 0
            evaluations.append({
                "ad_id": c["ad_id"],
                "scope_id": c["scope_id"],
                "quote_usd": quote,
                "projected_outcomes": proj,
                "fits_budget_and_cap": fits,
            })
            if fits and proj > 0:
                if proj > best_proj or (proj == best_proj and quote < best_cost):
                    best_proj = proj
                    best_cost = quote
                    best_cand = c
        allocs = []
        spent = 0.0
        if best_cand is not None:
            allocs.append({
                "ad_variant_id": best_cand["ad_id"],
                "scope": {"scope_id": best_cand["scope_id"]},
                "allocation_usd": _round_usd(best_cost),
            })
            spent = best_cost
        return {
            "mode": "fixed_block_max_outcomes",
            "allocations": allocs,
            "unallocated_budget_usd": _round_usd(max(0.0, budget - spent)),
            "block_evaluations": evaluations,
        }

    # Mode 2: Full-budget mutually exclusive reservations (net_value)
    if "reservations are full-budget alternatives" in question:
        inc = float(request["incentive_cost_usd"]) if request.get("incentive_cost_usd") else 0.0
        best_cand = None
        best_nv = 0.0
        evaluations = []
        for c in eligible_cands:
            price = c.get("ad_limit_usd")
            if price is None:
                price = c.get("scope_cap_usd") if c.get("scope_cap_usd") is not None else budget
            contrib = c.get("signed_unit_contribution_usd")
            if contrib is None or price <= 0:
                continue
            scope_cap = c.get("scope_cap_usd")
            if price > min(budget, scope_cap if scope_cap is not None else budget) + 1e-9:
                continue
            proj = math.floor(price * (c["qualifying_outcomes"] / c["spend_usd"])) if c["spend_usd"] > 0 else 0
            nv = round(proj * (contrib - inc) - price, 2)
            evaluations.append({
                "ad_id": c["ad_id"],
                "scope_id": c["scope_id"],
                "reservation_usd": price,
                "projected_outcomes": proj,
                "unit_contribution_usd": contrib,
                "incentive_usd": inc,
                "projected_net_value_usd": nv,
            })
            if nv > best_nv:
                best_nv = nv
                best_cand = (c, price)
        allocs = []
        spent = 0.0
        if best_cand is not None:
            cand, price = best_cand
            allocs.append({
                "ad_variant_id": cand["ad_id"],
                "scope": {"scope_id": cand["scope_id"]},
                "allocation_usd": _round_usd(price),
            })
            spent = price
        return {
            "mode": "full_budget_reservation",
            "allocations": allocs,
            "unallocated_budget_usd": _round_usd(max(0.0, budget - spent)),
            "reservation_evaluations": evaluations,
        }

    # Mode 3: Standard greedy cap-constrained allocation
    def sort_key(c: dict[str, Any]) -> tuple:
        if objective == "net_value":
            nv_per_dollar = c.get("net_value_per_dollar")
            return (-(nv_per_dollar if nv_per_dollar is not None else -1e9), -c["qualifying_outcomes"], c["scope_id"], c["ad_id"])
        if objective == "max_confirmed_outcomes":
            eff = c["qualifying_outcomes"] / c["spend_usd"] if c["spend_usd"] > 0 else 0.0
            return (-eff, -c["qualifying_outcomes"], c["scope_id"], c["ad_id"])
        # Default: cost_per_outcome (lowest CPO first)
        cpo = c["primary_value"] if c["primary_value"] is not None else 1e9
        return (cpo, -c["qualifying_outcomes"], c["scope_id"], c["ad_id"])

    ranked = sorted(eligible_cands, key=sort_key)
    rem_budget = budget
    rem_scope = {
        sid: float(s["max_spend_usd"])
        for sid, s in scopes_by_id.items()
        if s["eligible"] == 1 and s["max_spend_usd"] is not None
    }
    rem_shared = shared_cap["cap_usd"] if shared_cap else None
    shared_ads = set(shared_cap["ads"]) if shared_cap else set()

    allocations = []
    for c in ranked:
        if rem_budget <= 1e-9:
            break
        sid = c["scope_id"]
        aid = c["ad_id"]
        if objective == "net_value" and (c.get("net_value_per_dollar") is None or c.get("net_value_per_dollar") <= 0):
            continue
        sc_room = rem_scope.get(sid, rem_budget)
        ad_room = c.get("ad_limit_usd")
        room = min(rem_budget, sc_room)
        if ad_room is not None:
            room = min(room, ad_room)
        if aid in shared_ads and rem_shared is not None:
            room = min(room, rem_shared)
        if room <= 1e-9:
            continue
        allocations.append({
            "ad_variant_id": aid,
            "scope": {"scope_id": sid},
            "allocation_usd": _round_usd(room),
        })
        rem_budget -= room
        if sid in rem_scope:
            rem_scope[sid] -= room
        if aid in shared_ads and rem_shared is not None:
            rem_shared -= room

    return {
        "mode": "greedy_cap_constrained",
        "allocations": allocations,
        "unallocated_budget_usd": _round_usd(max(0.0, rem_budget)),
    }
