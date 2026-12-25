"""LLM como baseline de la etapa 2: Gemini zero-shot."""
from __future__ import annotations

import json
import os
import time

from ..contracts import Context, Extraction
from ..interfaces import Extractor
from ..registry import register
from ..schema import Tool
from .prompts import build_extraction_prompt

RETRYABLE = {429, 500, 502, 503, 504}


@register("extractor", "gemini")
class GeminiExtractor(Extractor):

    def __init__(self, model="gemini-3.5-flash-lite", max_retries=5, min_interval_s=0.0):
        self.model = model
        self.max_retries = max_retries
        self.min_interval_s = min_interval_s  # separación mínima entre llamadas (cuota)
        self._client = None
        self._last_call = 0.0

    def _get_client(self):
        if self._client is None:
            from dotenv import load_dotenv
            from google import genai

            load_dotenv()
            api_key = os.getenv("GEMINI_API_KEY")
            if not api_key:
                raise ValueError("No se encontró GEMINI_API_KEY")
            self._client = genai.Client(api_key=api_key)
        return self._client

    def _generate(self, prompt):
        client = self._get_client()
        for attempt in range(self.max_retries + 1):
            time.sleep(max(0.0, self._last_call + self.min_interval_s - time.monotonic()))
            self._last_call = time.monotonic()
            try:
                t0 = time.perf_counter()
                response = client.models.generate_content(
                    model=self.model,
                    contents=prompt,
                    config={"response_mime_type": "application/json"},
                )
                return response, (time.perf_counter() - t0) * 1000
            except Exception as e:
                # Un fallo de la API no es "no hay parámetros": si persiste, se propaga.
                if getattr(e, "code", None) not in RETRYABLE or attempt == self.max_retries:
                    raise
                time.sleep(min(60, 2 ** (attempt + 1)))

    def extract(self, query: str, tool: Tool, ctx: Context) -> Extraction:
        response, latency_ms = self._generate(build_extraction_prompt(query, tool))

        usage = getattr(response, "usage_metadata", None)
        meta = {
            "api_latency_ms": latency_ms,
            "input_tokens": getattr(usage, "prompt_token_count", None) or 0,
            "output_tokens": (getattr(usage, "candidates_token_count", None) or 0)
                             + (getattr(usage, "thoughts_token_count", None) or 0),
        }

        try:
            result = json.loads(response.text)
            values = result.get("values", {})
            references = result.get("references", {})
            if not isinstance(values, dict) or not isinstance(references, dict):
                raise ValueError("'values' y 'references' deben ser objetos")
        except (json.JSONDecodeError, TypeError, ValueError, AttributeError):
            # Salida mal formada: cuenta como fallo del modelo, sin detener la evaluación.
            meta["parse_error"] = response.text
            return Extraction(meta=meta)

        def clean(d):
            return {
                k: v for k, v in d.items()
                if k in tool.param_names
                and isinstance(v, (str, int, float)) and not isinstance(v, bool)
                and str(v).strip().lower() not in ("", "null", "none")
            }

        values = clean(values)
        references = {k: str(v) for k, v in clean(references).items() if k not in values}
        return Extraction(values=values, references=references, meta=meta)

    def cost_info(self):
        return {"provider": "Google Gemini API", "model": self.model,
                "device": "cloud", "trainable": False}