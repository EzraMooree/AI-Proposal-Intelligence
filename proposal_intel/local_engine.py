"""Free, offline engine: the same prompts and Pydantic schemas as the Claude engine, sent to a model
running on your own computer through LM Studio's local server (OpenAI-compatible API).

Setup (LM Studio):
  1. Download a model in LM Studio, e.g. Qwen3 8B or Llama 3.1 8B Instruct (an 8B model needs ~6 GB RAM).
  2. Load it with a context length of at least 32k tokens.
  3. Developer tab -> Start Server (default http://localhost:1234).

Local models are smaller than Claude, so expect slower runs and weaker judgments, especially on
subtle requirements and contradictions. Ollama works too: set PI_LOCAL_URL=http://localhost:11434/v1.
"""

from __future__ import annotations

import json
import os

import httpx
from pydantic import ValidationError

from .claude_engine import ROLE, ClaudeEngine, EvaluationError, T

ROLE_FAST = ROLE.replace(
    "Page numbers come from the <page number=\"...\"> tags.",
    "Page numbers come from the page attributes on the evidence passages.",
) + "\nBe brief: one-sentence rationales, quotes under 25 words."
from .documents import Document

LOCAL_URL = os.getenv("PI_LOCAL_URL", "http://localhost:1234/v1")
LOCAL_MODEL = os.getenv("PI_LOCAL_MODEL", "")  # empty: use the first model the server reports
# Small models have small context windows: above this many characters of response + KB text,
# rely on retrieved chunks only.
LOCAL_FULL_CONTEXT_CHARS = int(os.getenv("PI_LOCAL_CONTEXT_CHARS", "60000"))
# Fast mode (default on) keeps every prompt small so laptops with 8 GB RAM can cope:
#  - requirements are pulled from the RFP with the rule-based extractor when it finds enough of them
#  - the model never gets whole documents, only the few retrieved passages per requirement
#  - each call's output is capped
LOCAL_FAST = os.getenv("PI_LOCAL_FAST", "1") != "0"
LOCAL_MAX_TOKENS = int(os.getenv("PI_LOCAL_MAX_TOKENS", "2500"))


def local_server_status(url: str = LOCAL_URL, timeout: float = 2.0) -> tuple[bool, list[str]]:
    """(reachable, model ids) for the local server."""
    try:
        r = httpx.get(f"{url}/models", timeout=timeout)
        r.raise_for_status()
        return True, [m["id"] for m in r.json().get("data", [])]
    except Exception:  # noqa: BLE001
        return False, []


class LocalEngine(ClaudeEngine):
    def __init__(self, url: str = LOCAL_URL, model: str = LOCAL_MODEL, http: httpx.Client | None = None):
        self.url = url.rstrip("/")
        self.http = http or httpx.Client(timeout=httpx.Timeout(900.0, connect=5.0))
        self.usage: list[dict] = []
        self.effort = None
        if LOCAL_FAST:
            self.batch_size, self.top_k_response, self.top_k_kb, self.full_docs = 4, 2, 2, False
        if not model:
            try:
                r = self.http.get(f"{self.url}/models")
                r.raise_for_status()
                models = [m["id"] for m in r.json().get("data", []) if "embed" not in m["id"].lower()]
            except Exception as exc:  # noqa: BLE001
                raise EvaluationError(
                    f"Can't reach a local model server at {self.url}. Open LM Studio, load a model, and start the server."
                ) from exc
            if not models:
                raise EvaluationError("The local server is running but no model is loaded. Load one in LM Studio.")
            model = models[0]
        self.model = model

    def build_system(self, rfp: Document, response: Document, kb: list[Document]) -> tuple[list[dict], bool]:
        self._rfp, self._response, self._kb = rfp, response, kb
        if LOCAL_FAST:
            return [{"type": "text", "text": ROLE_FAST}], False
        size = sum(len(p.text) for d in [response, *kb] for p in d.pages)
        full = size <= LOCAL_FULL_CONTEXT_CHARS
        docs = [rfp, response, *kb] if full else [rfp]
        return self._system(docs), full

    def extract_requirements(self, system, rfp):
        if LOCAL_FAST:
            from .heuristic_engine import extract_requirements as rule_extract

            ex = rule_extract(rfp)
            if len(ex.requirements) >= 5:
                return ex
            # Unstructured RFP: fall back to the model, giving it only the RFP.
            return super().extract_requirements(self._system([rfp]), rfp)
        return super().extract_requirements(system, rfp)

    def holistic(self, system, extraction, assessments, response_name):
        if LOCAL_FAST:
            # Give the model the draft response (capped) so it can judge writing and claims; KB stays retrieval-only.
            text = "\n".join(f"[page {p.number}] {p.text}" for p in self._response.pages)[:12000]
            kb = "\n".join(f"[{d.name} page {p.number}] {p.text}" for d in self._kb for p in d.pages)[:6000]
            system = system + [{"type": "text", "text": f"<draft_response>\n{text}\n</draft_response>\n<knowledge_base_excerpt>\n{kb}\n</knowledge_base_excerpt>"}]
        return super().holistic(system, extraction, assessments, response_name)

    def _call(self, system: list[dict], prompt: str, schema: type[T], step: str) -> T:
        system_text = "\n\n".join(b["text"] for b in system)
        body = {
            "model": self.model,
            "temperature": 0,
            "max_tokens": LOCAL_MAX_TOKENS,
            "messages": [
                {"role": "system", "content": system_text},
                {"role": "user", "content": prompt + "\n\nRespond only with JSON matching the required schema."},
            ],
            "response_format": {
                "type": "json_schema",
                "json_schema": {"name": schema.__name__, "strict": True, "schema": schema.model_json_schema()},
            },
        }
        try:
            r = self.http.post(f"{self.url}/chat/completions", json=body)
        except httpx.HTTPError as exc:
            raise EvaluationError(f"Local model server stopped responding during {step}.") from exc
        if r.status_code != 200:
            raise EvaluationError(f"Local model error during {step}: {r.status_code} {r.text[:300]}")
        data = r.json()
        choice = data["choices"][0]
        u = data.get("usage") or {}
        self.usage.append({"step": step, "input": u.get("prompt_tokens", 0), "cache_write": 0, "cache_read": 0, "output": u.get("completion_tokens", 0)})
        if choice.get("finish_reason") == "length":
            raise EvaluationError(
                f"The local model ran out of context during {step}. Raise the context length in LM Studio (32k or more)."
            )
        text = choice["message"].get("content") or ""
        # Some reasoning models wrap output in <think>...</think> before the JSON.
        if "</think>" in text:
            text = text.split("</think>", 1)[1]
        text = text.strip().removeprefix("```json").removeprefix("```").removesuffix("```").strip()
        try:
            return schema.model_validate_json(text)
        except ValidationError as exc:
            try:
                json.loads(text)
                hint = "it returned JSON that doesn't fit the schema"
            except json.JSONDecodeError:
                hint = "it didn't return valid JSON"
            raise EvaluationError(f"The local model's {step} output could not be used ({hint}). Try a larger model.") from exc
