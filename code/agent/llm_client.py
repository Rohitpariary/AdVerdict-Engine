"""Multi-provider LLM client with structured JSON output and usage tracking."""

from __future__ import annotations

import json
import os
from typing import Any

from agent.usage import UsageTracker
from config import get_api_keys


class LLMClient:
    """Unified wrapper supporting Google Gemini, OpenAI, and Groq chat models."""

    def __init__(self, usage: UsageTracker | None = None) -> None:
        self.usage = usage or UsageTracker()
        self.keys = get_api_keys()
        self.provider, self.model = self._select_provider_and_model()

    def _select_provider_and_model(self) -> tuple[str | None, str | None]:
        override_provider = os.environ.get("LLM_PROVIDER", "").strip().lower()
        override_model = os.environ.get("LLM_MODEL", "").strip()

        if override_provider == "gemini" and self.keys["gemini"]:
            return "Google", override_model or "gemini-2.5-flash"
        if override_provider == "openai" and self.keys["openai"]:
            return "OpenAI", override_model or "gpt-4o-mini"
        if override_provider == "groq" and self.keys["groq"]:
            return "Groq", override_model or "llama-3.3-70b-versatile"

        if self.keys["gemini"]:
            return "Google", override_model or "gemini-2.5-flash"
        if self.keys["openai"]:
            return "OpenAI", override_model or "gpt-4o-mini"
        if self.keys["groq"]:
            return "Groq", override_model or "llama-3.3-70b-versatile"
        return None, None

    @property
    def is_available(self) -> bool:
        return self.provider is not None and self.model is not None

    def generate_json(self, system_prompt: str, user_prompt: str) -> dict[str, Any] | None:
        """Call the configured LLM and parse a JSON dictionary response."""
        if not self.is_available:
            return None

        if self.provider == "Google":
            return self._call_gemini(system_prompt, user_prompt)
        if self.provider in ("OpenAI", "Groq"):
            return self._call_openai_compat(system_prompt, user_prompt)
        return None

    def _call_gemini(self, system_prompt: str, user_prompt: str) -> dict[str, Any] | None:
        import google.generativeai as genai

        genai.configure(api_key=self.keys["gemini"])
        model = genai.GenerativeModel(
            model_name=self.model,
            system_instruction=system_prompt,
            generation_config={"response_mime_type": "application/json", "temperature": 0.1},
        )
        resp = model.generate_content(user_prompt)
        meta = getattr(resp, "usage_metadata", None)
        self.usage.record(
            provider="Google",
            model=self.model,
            calls=1,
            input_tokens=int(getattr(meta, "prompt_token_count", 0) or 0),
            output_tokens=int(getattr(meta, "candidates_token_count", 0) or 0),
        )
        return json.loads(resp.text)

    def _call_openai_compat(self, system_prompt: str, user_prompt: str) -> dict[str, Any] | None:
        from openai import OpenAI

        if self.provider == "Groq":
            client = OpenAI(api_key=self.keys["groq"], base_url="https://api.groq.com/openai/v1")
        else:
            client = OpenAI(api_key=self.keys["openai"])

        resp = client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            response_format={"type": "json_object"},
            temperature=0.1,
        )
        u = resp.usage
        self.usage.record(
            provider=self.provider,
            model=self.model,
            calls=1,
            input_tokens=int(getattr(u, "prompt_tokens", 0) or 0),
            output_tokens=int(getattr(u, "completion_tokens", 0) or 0),
        )
        content = resp.choices[0].message.content or "{}"
        return json.loads(content)
