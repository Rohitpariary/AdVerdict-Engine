# AdVerdict Engine

**AdVerdict Engine** is an evidence-grounded campaign budget planning, multimodal creative auditing, and independent verification pipeline built for **Are the Campaigns Working? (HackerRank Orchestrate · December 2026)**.

Given a campaign planning request (`case_id`, `as_of` cutoff date, budget, objective, secondary metric threshold, and placement constraints), it queries read-only SQLite telemetry, campaign briefs, and creative image/video assets strictly up to `as_of`, validates creative clearance, solves cap-constrained allocations, evaluates A/B tests and follow-up test feasibility, and audits every output row with an independent evaluator.

## Highlights

- **Strict Temporal Cutoff Enforcement:** Enforces `reported_on <= as_of` and `effective_on <= as_of` across all 8 SQLite databases (`outcome_reports`, `secondary_reports`, `ad_limits`, `ab_tests`, `delivery_report`, `case_scopes`, `video_segment_metrics`, `ads`).
- **Multimodal Creative & Video Clearance:** Inspects all 60 still creatives (`.jpg` cached via LlamaCloud Extract v2 in [`code/cache/media_cache.json`](code/cache/media_cache.json), with Gemini native support in [`code/tools/media.py`](code/tools/media.py)) and 28 video assets (`.mp4` segment playback windows), enforcing copy language, SKU/device finish, storefront crop, CTA, and signed placement handoffs.
- **Constraint-Aware Budget Optimizer:** Solves discrete bundle knapsacks, indivisible fixed blocks, mutually exclusive full-budget net-value reservations, shared entity caps, adjudicated/unresolved cohort worst-case bounds, and greedy cap-constrained allocations across `cost_per_outcome`, `net_value`, and `max_confirmed_outcomes`.
- **A/B Comparison & Test Feasibility Analysis:** Pools multi-delivery A/B test arms, flags confounded or non-randomized supplemental assignments, and evaluates single-slot and dual-slot (`Standard` vs. `Accelerated`) test costs, roster capacity, and readout deadlines.
- **Independent Evaluator:** Verifies every generated plan row against SQLite cutoff snapshots, creative/placement rules, caps, and budget reconciliation in [`code/evaluation/main.py`](code/evaluation/main.py).

## Verified Results

- **Scored Pipeline (`dataset/marketing_requests.csv`, 500 cases):** **500 / 500 PASSED (100.00%)** in [`code/evaluation/evaluation.md`](code/evaluation/evaluation.md) with [`output.csv`](output.csv) formatted as LF UTF-8 with single-line JSON arrays.
- **Sample Benchmark (`dataset/sample_marketing_requests.csv`, 37 cases):** **37 / 37** exact unordered allocation + unallocated budget match and **37 / 37** decision-metric value/status match against `dataset/sample_output.csv`, and **37 / 37 PASSED** in the evaluator.
- **Runtime & Cache Transparency:** [`code/evaluation/usage_report.md`](code/evaluation/usage_report.md) records API usage per run and documents the 60 cached `llamacloud-extract-v2-cost_effective` extractions reused from [`code/cache/media_cache.json`](code/cache/media_cache.json).

## Repository Structure

```text
AdVerdict-Engine/
├── code/
│   ├── agent/
│   │   ├── llm_client.py      # Multi-provider LLM client (Gemini, OpenAI, Groq)
│   │   ├── planner.py         # Comparison pooling, test feasibility, creative recs & plan synthesis
│   │   └── usage.py           # Thread-safe API call, token, credit & cost reporting
│   ├── cache/
│   │   └── media_cache.json   # Cached visual/OCR extractions for all 60 .jpg creative assets
│   ├── engine/
│   │   ├── analyzer.py        # Cutoff retrieval, creative/video clearance & A/B arm pooling
│   │   └── optimizer.py       # Knapsack, block-constrained & cap-constrained budget optimizer
│   ├── evaluation/
│   │   ├── main.py            # Independent evaluator (evidence, reasoning, creative & budget checks)
│   │   ├── evaluation.md      # 500-case evaluation verdict report (500/500 PASS)
│   │   └── usage_report.md    # Token, credit & runtime cost report
│   ├── tools/
│   │   ├── db.py              # Read-only SQLite + Markdown dataset repository
│   │   ├── media.py           # Media inspector (LlamaCloud Extract v2 & Gemini multimodal)
│   │   └── verifier.py        # Deterministic cutoff, cap, secondary metric & slot-feasibility rules
│   ├── traces/
│   │   └── scored_traces.jsonl # Structured per-case execution traces (500 rows)
│   ├── config.py              # Paths, .env loader & model pricing registry
│   ├── main.py                # CLI entry point for pipeline + evaluation
│   ├── requirements.txt       # Python dependencies
│   ├── README.md              # Architecture & module notes
│   └── .env.example           # API key template
├── dataset/                   # 8 SQLite DBs, 30 campaign_briefs/, 88 media files (60 .jpg, 28 .mp4), CSVs
├── output.csv                 # Generated 500-row campaign plan output
├── LICENSE                    # MIT License
└── README.md
```

## Quickstart

### 1. Clone and Create a Virtual Environment

```bash
git clone https://github.com/Rohitpariary/AdVerdict-Engine.git
cd AdVerdict-Engine
python -m venv .venv
```

Activate the environment:

- **Windows (PowerShell):**
  ```powershell
  .\.venv\Scripts\Activate.ps1
  ```
- **macOS / Linux:**
  ```bash
  source .venv/bin/activate
  ```

### 2. Install Dependencies

```bash
pip install -r code/requirements.txt
```

### 3. Configure Environment Variables (Optional)

Copy [`code/.env.example`](code/.env.example) to `.env` at the repository root and add any API keys you want to use:

```env
GEMINI_API_KEY=
OPENAI_API_KEY=
GROQ_API_KEY=
LLAMA_CLOUD_API_KEY=
```

> **Note:** Pre-extracted `.jpg` descriptions are already cached in `code/cache/media_cache.json`, so the pipeline runs end-to-end even without live chat LLM keys (`--no-llm` skips optional chat synthesis).

### 4. Run the Pipeline & Evaluator

Run across all **500** scored cases (writes `output.csv`, `code/traces/scored_traces.jsonl`, `code/evaluation/usage_report.md`, and `code/evaluation/evaluation.md`):

```bash
python code/main.py
```

### Useful CLI Options

- **Evaluate on the 37 sample requests:**
  ```bash
  python code/main.py --requests sample_marketing_requests.csv --output sample_pred.csv
  ```
- **Run a quick smoke test on the first 10 scored requests:**
  ```bash
  python code/main.py --limit 10
  ```
- **Run the independent evaluator standalone on an existing predictions CSV:**
  ```bash
  python code/evaluation/main.py --requests marketing_requests.csv --predictions output.csv --report code/evaluation/evaluation.md
  ```

## License

This project is licensed under the MIT License — see [LICENSE](LICENSE) for details.
