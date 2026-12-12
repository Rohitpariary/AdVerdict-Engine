# AdVerdict Engine

**Point-in-Time Campaign Decision Intelligence · Multimodal Creative Auditor · Constraint Optimizer · Zero-Trust Evaluator**

[![AdVerdict Engine CI](https://github.com/Rohitpariary/AdVerdict-Engine/actions/workflows/ci.yml/badge.svg)](https://github.com/Rohitpariary/AdVerdict-Engine/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/Python-3.11%20%7C%203.13-3776AB?logo=python&logoColor=white)
![Eval Pass Rate](https://img.shields.io/badge/Scored%20Eval-500%2F500%20PASS-2ea44f)
![Sample Benchmark](https://img.shields.io/badge/Ground%20Truth%20Match-37%2F37-2ea44f)
![License](https://img.shields.io/badge/License-MIT-blue)

**AdVerdict Engine** is an evidence-grounded AI decision system built to solve **Are the Campaigns Working? (HackerRank Orchestrate · December 2026)**. Rather than letting an LLM hallucinate over messy ad telemetry or leak future ground truth, it pairs **deterministic point-in-time SQLite verification**, **multimodal image/video creative auditing**, and **combinatorial budget optimization** with an **independent zero-trust evaluator** that verifies every allocation, metric, creative clearance, and citation before emission.

---

## System Architecture

```mermaid
flowchart LR
    subgraph Sources["Telemetry & Creative Store"]
        DB["8 Read-Only SQLite DBs\n(deliveries, outcomes, secondary KPIs, ad_limits, ab_tests)"]
        Briefs["30 Campaign Briefs\n(Markdown Policies)"]
        Media["88 Media Assets\n(60 JPGs and 28 MP4s)"]
    end

    subgraph Grounding["Point-in-Time & Multimodal Grounding"]
        Repo["DatasetRepository\n(SQLite RO URI Layer)"]
        Cutoff["Cutoff Verifier\n(reported_on and effective_on <= as_of)"]
        Vision["MediaInspector\n(LlamaCloud Extract v2 Cache + Gemini Vision/Video)"]
    end

    subgraph Decision["Optimization & Experiment Engine"]
        Analyzer["Case Analyzer\n(Creative Clearance + Pooled A/B & Cohort Bounds)"]
        Opt["Constraint Optimizer\n(Knapsack, Fixed Blocks, Shared Caps & Greedy)"]
        Planner["Plan Synthesizer\n(LLM Client or Verified Structured Synthesis)"]
    end

    subgraph Audit["Zero-Trust Audit & Artifacts"]
        Eval["Independent Evaluator\n(code/evaluation/main.py)"]
        Out["output.csv (500 rows)\nscored_traces.jsonl & evaluation.md"]
    end

    DB --> Repo --> Cutoff
    Briefs --> Repo
    Media --> Vision
    Cutoff --> Analyzer
    Vision --> Analyzer
    Analyzer --> Opt --> Planner --> Eval --> Out
```

---

## Decision & Audit Pipeline

Every incoming campaign planning request passes through six strict verification gates before budget is committed:

```mermaid
flowchart TD
    Req["Incoming Request\n(case_id, as_of, budget, objective, KPI guardrails)"] --> Gate1
    Gate1["1. Temporal Cutoff Snapshot\nFilter outcomes, secondary KPIs & ad_limits <= as_of;\nexclude provisional/operational exports"] --> Gate2
    Gate2["2. Multimodal Creative Clearance\nVerify JPG OCR/scene descriptions & MP4 segment windows\nagainst signed handoff & placement copy rules"] --> Gate3
    Gate3["3. KPI & Cohort Guardrails\nCheck secondary operator & adjudicated worst-case bounds\nfor unresolved delivery cohorts"] --> Gate4
    Gate4["4. Combinatorial Budget Optimizer\nSolve discrete bundles, mutual exclusivity, shared caps,\n& net-value / CPO / outcome maximization"] --> Gate5
    Gate5["5. A/B & Slot Feasibility\nPool arms, isolate confounded traffic & solve\nStandard vs. Accelerated budget/roster/deadline slots"] --> Gate6
    Gate6{"6. Independent Evaluator\nRe-verify metrics, caps, creative rules,\ncutoffs & budget sum?"}
    Gate6 -- PASS --> Emit["Emit Compact JSON Row +\nRow-Level Citations"]
    Gate6 -- FAIL --> Flag["Report Structured Mismatch"]
```

---

## Core Engineering Challenges Solved

| Engineering Domain | Challenge Addressed | Implemented Solution |
| --- | --- | --- |
| **Temporal Integrity** | Operational exports and future `reported_on` / `effective_on` rows cause subtle look-ahead leakage and conflate `pending` vs. zero confirmed outcomes. | [`tools/verifier.py`](code/tools/verifier.py) filters strictly at `<= as_of`, separates operational vs. signed snapshots, and preserves `null` vs. `0` semantics. |
| **Adversarial Media & Video Auditing** | Filenames and ad copy intentionally diverge from rendered pixels (e.g., black vs. white SKUs, dark vs. silver renders, swapped audio-free cuts, mid-video frames). | [`tools/media.py`](code/tools/media.py) & [`engine/analyzer.py`](code/engine/analyzer.py) verify cached LlamaCloud OCR/visual descriptions and millisecond `video_segment_metrics` bounds against active handoff policies. |
| **Constrained Optimization** | Real campaigns mix indivisible spend blocks, discrete bundle knapsacks, mutually exclusive full-budget reservations, shared ad caps, and unresolved cohort worst-case bounds. | [`engine/optimizer.py`](code/engine/optimizer.py) selects exact solver modes per request constraint topology (`cost_per_outcome`, `net_value`, `max_confirmed_outcomes`). |
| **Experiment & Slot Feasibility** | Multi-delivery A/B arms can include confounded supplemental assignments, or dual launch slots (`Standard` vs. `Accelerated`) with conflicting budget, unique-user, and readout deadlines. | [`agent/planner.py`](code/agent/planner.py) & `evaluate_test_feasibility` pool arm telemetry, flag non-randomized arms, and evaluate slot cost, unique-user caps, and settlement dates. |
| **Zero-Trust Verification** | Generative planning agents can silently violate caps, creative clearances, or budget conservation during formatting. | [`evaluation/main.py`](code/evaluation/main.py) runs independently against raw SQLite tables and cached media extractions to audit all 500 predictions row-by-row. |

---

## Tech Stack

| Layer | Technologies |
| --- | --- |
| **Language & Runtime** | Python 3.11 / 3.13 (`unittest`, `dataclasses`, `pathlib`, `csv`, `json`) |
| **Telemetry Storage** | SQLite 3 (read-only URI mode across 8 relational tables), Markdown policy briefs |
| **Multimodal Vision & OCR** | LlamaCloud Extract v2 (`cost_effective` 2×2 sheet batching -> cached in `media_cache.json`), Google Gemini native vision & video support |
| **LLM Synthesis** | Multi-provider client supporting Google Gemini, OpenAI, and Groq + token/credit cost tracking (`agent/usage.py`) |
| **HTTP & Validation** | `httpx`, `pydantic`, `pillow`, `python-dotenv`, `tqdm` |
| **Testing & CI** | Python `unittest` benchmark & invariant suite (`tests/test_adverdict.py`) + GitHub Actions Matrix CI (`.github/workflows/ci.yml`) |

---

## Verified Benchmarks & Output Telemetry

Metrics measured directly from [`output.csv`](output.csv), [`code/evaluation/evaluation.md`](code/evaluation/evaluation.md), and [`tests/test_adverdict.py`](tests/test_adverdict.py):

| Metric | Verified Result |
| --- | --- |
| **Scored Evaluator Pass Rate (`marketing_requests.csv`)** | **500 / 500 PASSED (100.00%)** |
| **Ground-Truth Sample Benchmark (`sample_marketing_requests.csv`)** | **37 / 37** exact allocation, unallocated budget & decision-metric match + **37 / 37 PASS** |
| **Funded vs. Safely Held Campaigns** | **496** funded plans (`$63,121.00` allocated) · **4** full-hold plans (`$7,015.00` withheld safely) |
| **Completed A/B Tests & Follow-Up Proposals** | **96** completed comparisons audited · **115** follow-up experiments designed/costed |
| **Creative Audits & Grounded Citations** | **256** creative recommendations · **6,595** verifiable row-level `evidence_refs` |
| **Automated Test Suite (`unittest`)** | **5 / 5** test groups passing in `~0.42s` (`python -m unittest discover -s tests -v`) |
| **Multimodal Asset Coverage** | **60 / 60** `.jpg` stills extracted & cached (`llamacloud-extract-v2-cost_effective`); **28** `.mp4` videos integrated |

---

## Repository Structure

```text
AdVerdict-Engine/
├── .github/workflows/
│   └── ci.yml                  # GitHub Actions CI matrix (Python 3.11 & 3.13)
├── code/
│   ├── agent/
│   │   ├── llm_client.py       # Multi-provider LLM client (Gemini, OpenAI, Groq)
│   │   ├── planner.py          # A/B pooling, test slot feasibility, recs & rationale synthesis
│   │   └── usage.py            # Thread-safe token, extraction credit & cost reporter
│   ├── cache/
│   │   └── media_cache.json    # Cached visual & OCR extractions for all 60 JPG creatives
│   ├── engine/
│   │   ├── analyzer.py         # Cutoff telemetry retrieval & creative/video clearance rules
│   │   └── optimizer.py        # Discrete knapsack, block, shared-cap & greedy budget solver
│   ├── evaluation/
│   │   ├── main.py             # Zero-trust independent evaluator CLI
│   │   ├── evaluation.md       # Per-case verdict report (500/500 PASS)
│   │   └── usage_report.md     # Token, credit & runtime configuration report
│   ├── tools/
│   │   ├── db.py               # Read-only SQLite + Markdown dataset loader
│   │   ├── media.py            # LlamaCloud Extract v2 & Gemini multimodal inspector
│   │   └── verifier.py         # Temporal cutoff, KPI threshold, cap & slot feasibility engine
│   ├── traces/
│   │   └── scored_traces.jsonl # Structured per-case execution traces (500 rows)
│   ├── config.py               # Paths, environment loader & pricing registry
│   ├── main.py                 # End-to-end CLI runner (pipeline + evaluator)
│   ├── requirements.txt        # Python package dependencies
│   ├── README.md               # Module-level architecture documentation
│   └── .env.example            # Provider API key template
├── dataset/                    # 8 SQLite DBs, 30 briefs, 88 media files (60 JPG, 28 MP4), CSVs
├── tests/
│   └── test_adverdict.py       # Cutoff, creative/video, dual-slot, sample benchmark & integrity tests
├── output.csv                  # Validated 500-row campaign plan output (LF, UTF-8)
├── LICENSE                     # MIT License
└── README.md
```

---

## Quickstart & CLI Usage

### 1. Clone & Set Up Environment

```bash
git clone https://github.com/Rohitpariary/AdVerdict-Engine.git
cd AdVerdict-Engine
python -m venv .venv
```

Activate the virtual environment and install dependencies:

- **Windows (PowerShell):**
  ```powershell
  .\.venv\Scripts\Activate.ps1
  pip install -r code\requirements.txt
  ```
- **macOS / Linux:**
  ```bash
  source .venv/bin/activate
  pip install -r code/requirements.txt
  ```

### 2. Run Automated Tests

```bash
python -m unittest discover -s tests -v
```

### 3. Run the Full Pipeline & Evaluator

Pre-extracted `.jpg` visual descriptions are bundled in [`code/cache/media_cache.json`](code/cache/media_cache.json), so the pipeline runs offline out-of-the-box (`python code/main.py`). To enable live multimodal video/LLM synthesis, copy [`code/.env.example`](code/.env.example) to `.env` and set `GEMINI_API_KEY`, `OPENAI_API_KEY`, `GROQ_API_KEY`, or `LLAMA_CLOUD_API_KEY`.

```bash
# Run all 500 scored requests -> output.csv + evaluation.md + usage_report.md + scored_traces.jsonl
python code/main.py

# Run against the 37-case sample benchmark
python code/main.py --requests sample_marketing_requests.csv --output sample_pred.csv

# Run deterministic synthesis without calling a chat LLM
python code/main.py --no-llm

# Run independent evaluator standalone
python code/evaluation/main.py --requests marketing_requests.csv --predictions output.csv --report code/evaluation/evaluation.md
```

---

## License

Released under the [MIT License](LICENSE).
