"""Thread-safe token, credit, and cost tracker across LLM and VLM providers."""

from __future__ import annotations

import json
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from config import CACHE_DIR, MODEL_PRICING_USD, get_api_keys


@dataclass
class ModelUsageStats:
    provider: str
    model: str
    calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    credits: float = 0.0

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens

    def estimated_cost_usd(self) -> float:
        pricing = MODEL_PRICING_USD.get(self.model, {})
        if "per_credit" in pricing:
            return self.credits * pricing["per_credit"]
        inp = (self.input_tokens / 1_000_000.0) * pricing.get("input_per_1m", 0.0)
        out = (self.output_tokens / 1_000_000.0) * pricing.get("output_per_1m", 0.0)
        return inp + out


class UsageTracker:
    """Collects model call counts, token counts, credits, and estimated costs."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._stats: dict[tuple[str, str], ModelUsageStats] = {}

    def record(
        self,
        provider: str,
        model: str,
        calls: int = 1,
        input_tokens: int = 0,
        output_tokens: int = 0,
        credits: float = 0.0,
    ) -> None:
        with self._lock:
            key = (provider, model)
            if key not in self._stats:
                self._stats[key] = ModelUsageStats(provider=provider, model=model)
            s = self._stats[key]
            s.calls += calls
            s.input_tokens += input_tokens
            s.output_tokens += output_tokens
            s.credits += credits

    def summary(self, num_requests: int) -> dict[str, Any]:
        with self._lock:
            rows = list(self._stats.values())
        total_calls = sum(r.calls for r in rows)
        total_in = sum(r.input_tokens for r in rows)
        total_out = sum(r.output_tokens for r in rows)
        total_tokens = total_in + total_out
        total_credits = sum(r.credits for r in rows)
        total_cost = sum(r.estimated_cost_usd() for r in rows)
        denom = max(1, num_requests)
        return {
            "num_requests": num_requests,
            "total_calls": total_calls,
            "total_input_tokens": total_in,
            "total_output_tokens": total_out,
            "total_tokens": total_tokens,
            "avg_tokens_per_request": total_tokens / denom,
            "total_credits": total_credits,
            "estimated_total_cost_usd": total_cost,
            "estimated_cost_per_request_usd": total_cost / denom,
            "per_model": [
                {
                    "provider": r.provider,
                    "model": r.model,
                    "calls": r.calls,
                    "input_tokens": r.input_tokens,
                    "output_tokens": r.output_tokens,
                    "total_tokens": r.total_tokens,
                    "credits": r.credits,
                    "estimated_cost_usd": r.estimated_cost_usd(),
                }
                for r in rows
            ],
        }

    def save_json(self, path: Path, num_requests: int) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.summary(num_requests), indent=2), encoding="utf-8")

    def render_markdown(self, num_requests: int) -> str:
        s = self.summary(num_requests)
        lines = [
            "# Token Usage and Cost Report",
            "",
            f"- **Scored Requests:** {s['num_requests']}",
            f"- **Total Model/API Calls:** {s['total_calls']}",
            f"- **Total Input Tokens:** {s['total_input_tokens']:,}",
            f"- **Total Output Tokens:** {s['total_output_tokens']:,}",
            f"- **Total Tokens:** {s['total_tokens']:,}",
            f"- **Average Tokens per Request:** {s['avg_tokens_per_request']:.2f}",
            f"- **Total Extraction Credits:** {s['total_credits']:.1f}",
            f"- **Estimated Total Cost (USD):** ${s['estimated_total_cost_usd']:.4f}",
            f"- **Estimated Cost per Request (USD):** ${s['estimated_cost_per_request_usd']:.6f}",
            "",
            "## Per-Model Breakdown",
            "",
            "| Provider | Model | Calls | Input Tokens | Output Tokens | Total Tokens | Credits | Est. Cost (USD) |",
            "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        if not s["per_model"]:
            lines.append("| (none) | (cached / no API calls in this run) | 0 | 0 | 0 | 0 | 0.0 | $0.0000 |")
        else:
            for m in s["per_model"]:
                lines.append(
                    f"| {m['provider']} | {m['model']} | {m['calls']} | "
                    f"{m['input_tokens']:,} | {m['output_tokens']:,} | {m['total_tokens']:,} | "
                    f"{m['credits']:.1f} | ${m['estimated_cost_usd']:.4f} |"
                )
        lines.append("")
        lines.append("## Cached Media Extractions & Runtime Notes")
        lines.append("")
        cache_path = CACHE_DIR / "media_cache.json"
        if cache_path.exists():
            try:
                cached = json.loads(cache_path.read_text(encoding="utf-8"))
                sources: dict[str, int] = {}
                for item in cached.values():
                    src = str(item.get("source") or "unknown")
                    sources[src] = sources.get(src, 0) + 1
                src_str = ", ".join(f"{k}: {v}" for k, v in sorted(sources.items()))
                lines.append(f"- **Media Cache Entries Reused (`cache/media_cache.json`):** {len(cached)} assets ({src_str}).")
            except Exception:
                lines.append("- **Media Cache:** Present at `cache/media_cache.json`.")
        keys = get_api_keys()
        active_chat = [p for p in ("gemini", "openai", "groq") if keys.get(p)]
        if active_chat:
            lines.append(f"- **Chat LLM Providers Configured:** {', '.join(active_chat)}.")
        else:
            lines.append("- **Chat LLM Providers Configured:** None (`GEMINI_API_KEY` / `OPENAI_API_KEY` / `GROQ_API_KEY` unset; structured deterministic evidence synthesis used with `LLAMA_CLOUD_API_KEY` media extractions).")
        lines.append("")
        return "\n".join(lines)
