"""Multimodal media inspector supporting Gemini (images + videos) and LlamaCloud Extract v2 (images) with caching."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import httpx
from PIL import Image, ImageDraw

from agent.usage import UsageTracker
from config import CACHE_DIR, DATASET_DIR, get_api_keys


class MediaInspector:
    """Inspects local ad creatives (.jpg and .mp4) and caches extracted details."""

    def __init__(
        self,
        dataset_dir: Path = DATASET_DIR,
        cache_path: Path = CACHE_DIR / "media_cache.json",
        usage: UsageTracker | None = None,
    ) -> None:
        self.dataset_dir = dataset_dir
        self.cache_path = cache_path
        self.usage = usage or UsageTracker()
        self._cache: dict[str, dict[str, Any]] = self._load_cache()

    def _load_cache(self) -> dict[str, dict[str, Any]]:
        if self.cache_path.exists():
            try:
                return json.loads(self.cache_path.read_text(encoding="utf-8"))
            except Exception:
                return {}
        return {}

    def save_cache(self) -> None:
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        self.cache_path.write_text(json.dumps(self._cache, indent=2, ensure_ascii=False), encoding="utf-8")

    def get_cached(self, media_path: str) -> dict[str, Any] | None:
        return self._cache.get(media_path)

    def inspect_media(self, media_path: str) -> dict[str, Any]:
        """Inspect one media asset, returning cached results when available."""
        if not media_path:
            return {"media_path": "", "kind": "text_only", "visible_text": "", "visual_details": "Text-only ad."}
        if media_path in self._cache:
            return self._cache[media_path]

        full_path = self.dataset_dir / media_path
        if not full_path.exists():
            return {"media_path": media_path, "kind": "missing", "visible_text": "", "visual_details": "File missing."}

        keys = get_api_keys()
        ext = full_path.suffix.lower()

        if ext in (".jpg", ".jpeg", ".png"):
            if keys["gemini"]:
                res = self._inspect_image_gemini(media_path, full_path, keys["gemini"])
                self._cache[media_path] = res
                self.save_cache()
                return res
            if keys["llama_cloud"]:
                self.batch_extract_images_llamacloud([media_path], keys["llama_cloud"])
                if media_path in self._cache:
                    return self._cache[media_path]
        elif ext == ".mp4":
            if keys["gemini"]:
                res = self._inspect_video_gemini(media_path, full_path, keys["gemini"])
                self._cache[media_path] = res
                self.save_cache()
                return res

        return {
            "media_path": media_path,
            "kind": "video" if ext == ".mp4" else "image",
            "visible_text": "",
            "visual_details": f"Local {ext} file at {media_path} (no multimodal VLM key configured for {ext}).",
            "source": "uninspected",
        }

    def batch_extract_images_llamacloud(
        self,
        media_paths: list[str],
        api_key: str,
        batch_size: int = 4,
        tier: str = "cost_effective",
    ) -> int:
        """Inspect uncached .jpg/.png images in 2x2 contact sheets via LlamaCloud Extract v2."""
        todo = [p for p in media_paths if p and p not in self._cache and (self.dataset_dir / p).exists()]
        if not todo:
            return 0

        headers = {"Authorization": f"Bearer {api_key}"}
        extracted_count = 0
        tmp_dir = CACHE_DIR / "_sheets"
        tmp_dir.mkdir(parents=True, exist_ok=True)

        schema = {
            "type": "object",
            "properties": {
                "items": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "label": {"type": "string", "description": "Exact ITEM_i header and media path"},
                            "visible_text": {
                                "type": "string",
                                "description": "All exact text visible in this image panel, verbatim including addresses, headers, badges, overlays, and CTAs",
                            },
                            "visual_details": {
                                "type": "string",
                                "description": "Detailed description of products, people, scenes, objects, colors, framing, top vs bottom layout, and any storefront/address cues",
                            },
                        },
                        "required": ["label", "visible_text", "visual_details"],
                    },
                }
            },
            "required": ["items"],
        }

        for i in range(0, len(todo), batch_size):
            chunk = todo[i : i + batch_size]
            cols = 2
            rows = (len(chunk) + 1) // 2
            cell_w, cell_h = 800, 800
            sheet = Image.new("RGB", (cell_w * cols, cell_h * rows), (255, 255, 255))
            draw = ImageDraw.Draw(sheet)

            for idx, rel in enumerate(chunk):
                im = Image.open(self.dataset_dir / rel).convert("RGB")
                im.thumbnail((cell_w - 20, cell_h - 60))
                x0 = (idx % cols) * cell_w
                y0 = (idx // cols) * cell_h
                draw.rectangle([x0, y0, x0 + cell_w - 1, y0 + 40], fill=(20, 20, 20))
                draw.text((x0 + 10, y0 + 12), f"ITEM_{idx}: {rel}", fill=(255, 255, 255))
                sheet.paste(im, (x0 + 10, y0 + 45))

            sheet_file = tmp_dir / f"sheet_{i // batch_size:02d}.jpg"
            sheet.save(sheet_file, quality=92)

            with sheet_file.open("rb") as f:
                up = httpx.post(
                    "https://api.cloud.llamaindex.ai/api/v1/files",
                    headers=headers,
                    files={"upload_file": (sheet_file.name, f, "image/jpeg")},
                    timeout=45,
                )
            up.raise_for_status()
            fid = up.json()["id"]

            ext_resp = httpx.post(
                "https://api.cloud.llamaindex.ai/api/v2/extract",
                headers=headers,
                json={"file_input": fid, "configuration": {"tier": tier, "data_schema": schema}},
                timeout=30,
            )
            ext_resp.raise_for_status()
            jid = ext_resp.json()["id"]

            result_json = None
            for _ in range(45):
                time.sleep(2)
                poll = httpx.get(
                    f"https://api.cloud.llamaindex.ai/api/v2/extract/{jid}?expand=usage",
                    headers=headers,
                    timeout=20,
                )
                poll.raise_for_status()
                body = poll.json()
                if body.get("status") in ("COMPLETED", "SUCCESS"):
                    result_json = body
                    break
                if body.get("status") in ("FAILED", "ERROR"):
                    raise RuntimeError(f"LlamaCloud extract failed: {body.get('error_message')}")

            if not result_json:
                raise TimeoutError(f"LlamaCloud extract timed out for job {jid}")

            credits = float((result_json.get("usage") or {}).get("credits") or 0.0)
            self.usage.record(
                provider="LlamaCloud",
                model=f"llamacloud-extract-v2-{tier.replace('_', '-')}",
                calls=1,
                credits=credits,
            )

            items = (result_json.get("extract_result") or {}).get("items") or []
            for idx, rel in enumerate(chunk):
                matched = None
                for it in items:
                    lbl = str(it.get("label") or "")
                    if f"ITEM_{idx}" in lbl or rel in lbl:
                        matched = it
                        break
                if matched is None and idx < len(items):
                    matched = items[idx]
                if matched:
                    self._cache[rel] = {
                        "media_path": rel,
                        "kind": "image",
                        "visible_text": str(matched.get("visible_text") or "").strip(),
                        "visual_details": str(matched.get("visual_details") or "").strip(),
                        "source": f"llamacloud-extract-v2-{tier}",
                    }
                    extracted_count += 1
            self.save_cache()

        return extracted_count

    def _inspect_image_gemini(self, media_path: str, full_path: Path, api_key: str) -> dict[str, Any]:
        import google.generativeai as genai

        genai.configure(api_key=api_key)
        model_name = "gemini-2.5-flash"
        model = genai.GenerativeModel(model_name)
        im = Image.open(full_path)
        prompt = (
            "Inspect this advertisement image carefully. Return valid JSON with keys: "
            "'visible_text' (all exact text visible top-to-bottom including addresses, overlays, badges, CTA), "
            "'visual_details' (objects, people, product framing, setting, colors, top vs bottom layout)."
        )
        resp = model.generate_content([prompt, im])
        meta = getattr(resp, "usage_metadata", None)
        self.usage.record(
            provider="Google",
            model=model_name,
            calls=1,
            input_tokens=int(getattr(meta, "prompt_token_count", 0) or 0),
            output_tokens=int(getattr(meta, "candidates_token_count", 0) or 0),
        )
        raw = resp.text.strip().strip("`")
        if raw.startswith("json"):
            raw = raw[4:].strip()
        try:
            parsed = json.loads(raw)
        except Exception:
            parsed = {"visible_text": "", "visual_details": resp.text}
        return {
            "media_path": media_path,
            "kind": "image",
            "visible_text": str(parsed.get("visible_text", "")),
            "visual_details": str(parsed.get("visual_details", "")),
            "source": model_name,
        }

    def _inspect_video_gemini(self, media_path: str, full_path: Path, api_key: str) -> dict[str, Any]:
        import google.generativeai as genai

        genai.configure(api_key=api_key)
        model_name = "gemini-2.5-flash"
        uploaded = genai.upload_file(path=str(full_path))
        while uploaded.state.name == "PROCESSING":
            time.sleep(2)
            uploaded = genai.get_file(uploaded.name)
        model = genai.GenerativeModel(model_name)
        prompt = (
            "Inspect this advertisement video with timestamps (MM:SS.s). Return valid JSON with keys: "
            "'visible_text' (on-screen text/captions and timestamps), "
            "'visual_details' (scene-by-scene breakdown with exact timestamps from 00:00 to end, products shown, opening scene, audio/narration cues)."
        )
        resp = model.generate_content([uploaded, prompt])
        meta = getattr(resp, "usage_metadata", None)
        self.usage.record(
            provider="Google",
            model=model_name,
            calls=1,
            input_tokens=int(getattr(meta, "prompt_token_count", 0) or 0),
            output_tokens=int(getattr(meta, "candidates_token_count", 0) or 0),
        )
        raw = resp.text.strip().strip("`")
        if raw.startswith("json"):
            raw = raw[4:].strip()
        try:
            parsed = json.loads(raw)
        except Exception:
            parsed = {"visible_text": "", "visual_details": resp.text}
        return {
            "media_path": media_path,
            "kind": "video",
            "visible_text": str(parsed.get("visible_text", "")),
            "visual_details": str(parsed.get("visual_details", "")),
            "source": model_name,
        }
