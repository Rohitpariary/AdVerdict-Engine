# Campaign Budget & Creative Planning Agent

## Overview
This solution implements an evidence-grounded campaign budget and creative planning agent plus an independent evaluator for **Are the Campaigns Working? (HackerRank Orchestrate · December 2026)**.

### Architecture
- `tools/db.py`: Read-only SQLite + Markdown retrieval layer enforcing `reported_on <= as_of` and `effective_on <= as_of` cutoffs across all 8 databases and 30 campaign briefs.
- `tools/media.py`: Multimodal creative inspector supporting Google Gemini (native `.jpg` + `.mp4` inspection) and LlamaCloud Extract v2 (batched `.jpg` OCR & visual scene extraction) with disk caching in `cache/media_cache.json`.
- `tools/verifier.py`: Deterministic verification for signed vs operational outcome snapshots, secondary metric operators, active `ad_limits`, shared ad caps, adjudicated/unresolved worst-case bounds, and A/B test cost & deadline feasibility.
- `engine/analyzer.py`: Reconstructs per-case evidence, pools multi-delivery A/B test arms, checks creative/CTA/crop/video-segment placement rules, and flags peer/confounded benchmarks.
- `engine/optimizer.py`: Solves discrete bundle knapsacks, indivisible fixed blocks, mutually exclusive full-budget net-value reservations, and greedy cap-constrained allocations (`cost_per_outcome`, `net_value`, `max_confirmed_outcomes`).
- `agent/llm_client.py` & `agent/planner.py`: Synthesizes creative recommendations, comparison findings, citations, and rationales from verified tool outputs, while preserving verified allocations and metrics.
- `evaluation/main.py`: Independent evaluator checking Evidence, Reasoning, and Decision invariants for every case and writing `evaluation/evaluation.md`.

## Setup
1. Install Python 3.10+ dependencies:
   ```bash
   pip install -r code/requirements.txt
   ```
2. Copy `code/.env.example` to `.env` in the repository root and configure your API key (`GEMINI_API_KEY` recommended for native image + video inspection, or `OPENAI_API_KEY` / `GROQ_API_KEY` / `LLAMA_CLOUD_API_KEY`).

## Run Commands
Generate `output.csv` at the repository root, run the evaluator, and generate usage/evaluation reports:
```bash
python code/main.py
```

Run evaluator standalone:
```bash
python code/evaluation/main.py --requests marketing_requests.csv --predictions output.csv --report code/evaluation/evaluation.md
```

## Notes on Comparisons, Evaluation & Reproducibility
- Completed `ab_tests` are reconstructed strictly as of `as_of`, pooling multi-delivery arms and flagging confounded or non-randomized supplemental assignments before crediting single elements.
- Proposed tests include `estimated_cost_usd`, `available_for_test_usd`, `fits_budget`, and `fits_deadline` whenever test prices or slot schedules appear in the request or `ad_limits`.
- All numeric metrics, cutoff filters, and allocation constraints are deterministically verified; LLM synthesis introduces minor phrasing variation across runs unless `temperature` is 0 or `--no-llm` is used.
