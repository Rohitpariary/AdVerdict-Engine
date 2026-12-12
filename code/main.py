"""CLI entry point for the HackerRank Orchestrate December 2026 campaign planning agent."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

CODE_DIR = Path(__file__).resolve().parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from agent.llm_client import LLMClient
from agent.planner import generate_plan_row
from agent.usage import UsageTracker
from config import CACHE_DIR, EVAL_DIR, OUTPUT_CSV_PATH, TRACES_DIR
from engine.analyzer import analyze_case
from evaluation.main import run_evaluation
from tools.db import DatasetRepository
from tools.media import MediaInspector

OUTPUT_COLUMNS = [
    "case_id",
    "allocations_json",
    "unallocated_budget_usd",
    "decision_metrics_json",
    "creative_recommendations_json",
    "comparisons_json",
    "evidence_refs_json",
    "rationale",
]


def run_pipeline(
    requests_file: str = "marketing_requests.csv",
    output_path: Path = OUTPUT_CSV_PATH,
    limit: int | None = None,
    use_llm: bool = True,
    run_eval: bool = True,
) -> None:
    repo = DatasetRepository()
    usage = UsageTracker()
    media = MediaInspector(usage=usage)
    llm = LLMClient(usage=usage) if use_llm else None

    try:
        requests = repo.load_requests(requests_file)
        if limit is not None:
            requests = requests[:limit]

        # Pre-warm media cache for any uncached .jpg assets if LlamaCloud or Gemini is available
        if use_llm and media.usage is not None:
            from config import get_api_keys
            keys = get_api_keys()
            if keys["llama_cloud"] and not keys["gemini"]:
                all_media = [
                    r["media_path"]
                    for r in repo._conns["ads"].execute("SELECT DISTINCT media_path FROM ads WHERE media_path != ''")
                ]
                jpg_files = []
                for mp in all_media:
                    for part in mp.splitlines():
                        part = part.strip()
                        if part.lower().endswith(".jpg"):
                            jpg_files.append(part)
                media.batch_extract_images_llamacloud(sorted(set(jpg_files)), keys["llama_cloud"])

        rows_out = []
        traces = []
        for req in requests:
            analysis = analyze_case(req, repo, media)
            row, trace = generate_plan_row(req, analysis, llm=llm)
            rows_out.append(row)
            traces.append(trace)

        output_path.parent.mkdir(parents=True, exist_ok=True)
        with output_path.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=OUTPUT_COLUMNS, lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows_out)

        TRACES_DIR.mkdir(parents=True, exist_ok=True)
        trace_file = TRACES_DIR / ("sample_traces.jsonl" if "sample" in requests_file else "scored_traces.jsonl")
        with trace_file.open("w", encoding="utf-8", newline="\n") as tf:
            for tr in traces:
                tf.write(json.dumps(tr, ensure_ascii=False) + "\n")

        usage_md = usage.render_markdown(len(requests))
        (EVAL_DIR / "usage_report.md").write_text(usage_md, encoding="utf-8")
        print(f"Generated {len(rows_out)} plans -> {output_path}")
        print(f"Saved traces -> {trace_file}")
        print(f"Saved usage report -> {EVAL_DIR / 'usage_report.md'}")

        if run_eval:
            passed, total = run_evaluation(
                requests_file=requests_file,
                predictions_path=output_path,
                report_path=EVAL_DIR / "evaluation.md",
            )
            print(f"Evaluator verdict: {passed}/{total} PASSED")
    finally:
        repo.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run the December 2026 campaign planning agent.")
    parser.add_argument("--requests", default="marketing_requests.csv", help="Input CSV inside dataset/")
    parser.add_argument("--output", default=str(OUTPUT_CSV_PATH), help="Output CSV path")
    parser.add_argument("--limit", type=int, default=None, help="Optional limit on number of requests")
    parser.add_argument("--no-llm", action="store_true", help="Skip chat LLM synthesis step")
    parser.add_argument("--skip-eval", action="store_true", help="Skip running evaluator after generation")
    args = parser.parse_args()

    run_pipeline(
        requests_file=args.requests,
        output_path=Path(args.output),
        limit=args.limit,
        use_llm=not args.no_llm,
        run_eval=not args.skip_eval,
    )
