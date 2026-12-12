"""Configuration, paths, environment loading, and model pricing registry."""

from __future__ import annotations

import os
from pathlib import Path
from dotenv import load_dotenv

CODE_DIR = Path(__file__).resolve().parent
REPO_ROOT = CODE_DIR.parent
DATASET_DIR = REPO_ROOT / "dataset"
CAMPAIGN_BRIEFS_DIR = DATASET_DIR / "campaign_briefs"
MEDIA_DIR = DATASET_DIR / "media"
CACHE_DIR = CODE_DIR / "cache"
TRACES_DIR = CODE_DIR / "traces"
EVAL_DIR = CODE_DIR / "evaluation"
OUTPUT_CSV_PATH = REPO_ROOT / "output.csv"

for _env_candidate in (REPO_ROOT / ".env", CODE_DIR / ".env"):
    if _env_candidate.exists():
        load_dotenv(_env_candidate, override=False)


def get_api_keys() -> dict[str, str]:
    """Return configured API keys (empty string if unset)."""
    return {
        "gemini": os.environ.get("GEMINI_API_KEY", "").strip(),
        "openai": os.environ.get("OPENAI_API_KEY", "").strip(),
        "groq": os.environ.get("GROQ_API_KEY", "").strip(),
        "llama_cloud": os.environ.get("LLAMA_CLOUD_API_KEY", "").strip(),
    }


# Pricing per 1M tokens (USD) or per credit for usage reporting
MODEL_PRICING_USD = {
    "gemini-2.5-flash": {"input_per_1m": 0.15, "output_per_1m": 0.60},
    "gemini-2.5-pro": {"input_per_1m": 1.25, "output_per_1m": 10.00},
    "gpt-4o-mini": {"input_per_1m": 0.15, "output_per_1m": 0.60},
    "gpt-4o": {"input_per_1m": 2.50, "output_per_1m": 10.00},
    "llama-3.3-70b-versatile": {"input_per_1m": 0.59, "output_per_1m": 0.79},
    "llamacloud-extract-v2-cost-effective": {"per_credit": 0.0015},
    "llamacloud-extract-v2-agentic": {"per_credit": 0.0015},
}
