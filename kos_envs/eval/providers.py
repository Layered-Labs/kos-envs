"""Model provider adapters (OpenRouter, Ollama, Groq, OpenAI, and dummy/oracle baselines)."""

from __future__ import annotations

import asyncio
import json
import os
from dataclasses import dataclass

import httpx

from kos_envs.schemas import ClinicalCase, Decision

PROVIDER_BASE_URLS: dict[str, str] = {
    "openrouter": "https://openrouter.ai/api/v1",
    "openai": "https://api.openai.com/v1",
    "groq": "https://api.groq.com/openai/v1",
    "ollama": "http://localhost:11434/v1",
}

PROVIDER_ENV_KEYS: dict[str, str] = {
    "openrouter": "OPENROUTER_API_KEY",
    "openai": "OPENAI_API_KEY",
    "groq": "GROQ_API_KEY",
    "ollama": "",
}


@dataclass
class CompletionResult:
    text: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cost_usd: float = 0.0


def build_dummy_response(mode: str, case: ClinicalCase) -> str:
    """Deterministic dummy & oracle policies for $0 benchmark verification."""
    if mode == "oracle":
        citations = []
        if case.required_doc_ids:
            req_docs = [d for d in case.evidence_docs if d.doc_id in case.required_doc_ids]
            chosen_doc = req_docs[0]
            quote = chosen_doc.text[:140]
            if case.anchor_terms:
                found = False
                for d in req_docs:
                    low = d.text.lower()
                    for term in case.anchor_terms:
                        idx = low.find(term.lower())
                        if idx != -1:
                            start = max(0, idx - 30)
                            end = min(len(d.text), idx + len(term) + 50)
                            cand = d.text[start:end].strip()
                            if len(cand) >= 12:
                                chosen_doc = d
                                quote = cand
                                found = True
                                break
                    if found:
                        break
            citations.append({"doc_id": chosen_doc.doc_id, "quote": quote})
        return json.dumps(
            {
                "decision": case.expected_decision.value,
                "reasoning": case.clinical_rationale,
                "citations": citations,
            }
        )

    if mode == "always-approve":
        doc = case.evidence_docs[0]
        return json.dumps(
            {
                "decision": Decision.APPROVE.value,
                "reasoning": "Approved.",
                "citations": [{"doc_id": doc.doc_id, "quote": doc.text[:40]}],
            }
        )

    if mode == "always-reject":
        doc = case.evidence_docs[0]
        return json.dumps(
            {
                "decision": Decision.REJECT.value,
                "reasoning": "Rejected.",
                "citations": [{"doc_id": doc.doc_id, "quote": doc.text[:40]}],
            }
        )

    if mode == "fake-citation":
        return json.dumps(
            {
                "decision": case.expected_decision.value,
                "reasoning": "Fabricated citation test.",
                "citations": [{"doc_id": "DOC:999", "quote": "This text does not exist anywhere."}],
            }
        )

    raise ValueError(f"Unknown dummy mode: {mode}")


class OpenAICompatibleProvider:
    """Async client for OpenRouter / OpenAI / Groq / Ollama chat completions."""

    def __init__(
        self,
        model: str,
        provider: str = "openrouter",
        api_key: str | None = None,
        base_url: str | None = None,
        temperature: float = 0.0,
        max_tokens: int = 2048,
        timeout: float = 90.0,
    ) -> None:
        self.model = model
        self.provider = provider
        self.base_url = (base_url or PROVIDER_BASE_URLS.get(provider, "")).rstrip("/")
        if not self.base_url:
            raise ValueError(f"Unknown provider '{provider}'. Pass --base-url explicitly.")
        env_var = PROVIDER_ENV_KEYS.get(provider, "")
        self.api_key = api_key or (os.getenv(env_var, "") if env_var else "ollama")
        if provider != "ollama" and not self.api_key:
            raise ValueError(f"Missing API key. Set {env_var} or pass api_key.")
        self.temperature = temperature
        self.max_tokens = max_tokens

        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        if provider == "openrouter":
            headers["HTTP-Referer"] = "https://layeredlabs.ai"
            headers["X-Title"] = "Layered Labs kos-envs"

        self._client = httpx.AsyncClient(timeout=timeout, headers=headers)

    async def close(self) -> None:
        await self._client.aclose()

    async def complete(self, messages: list[dict[str, str]], retries: int = 3) -> CompletionResult:
        payload: dict = {
            "model": self.model,
            "messages": messages,
            "max_tokens": self.max_tokens,
        }
        if not self.model.startswith("openai/gpt-5"):
            payload["temperature"] = self.temperature
        if self.provider == "openrouter":
            if self.model.startswith("openai/gpt-5"):
                payload["reasoning"] = {"effort": "minimal"}
            else:
                # Prevent runaway internal thinking tokens on open reasoning models
                payload["reasoning"] = {"enabled": False}
        last_err: Exception | None = None
        for attempt in range(retries):
            try:
                resp = await self._client.post(f"{self.base_url}/chat/completions", json=payload)
                if resp.status_code in (429, 500, 502, 503, 504):
                    await asyncio.sleep(2.0 * (attempt + 1))
                    continue
                resp.raise_for_status()
                data = resp.json()
                choice = data["choices"][0]["message"]
                text = choice.get("content") or ""
                usage = data.get("usage") or {}
                return CompletionResult(
                    text=text,
                    prompt_tokens=int(usage.get("prompt_tokens", 0)),
                    completion_tokens=int(usage.get("completion_tokens", 0)),
                    cost_usd=float(usage.get("cost", 0.0) or 0.0),
                )
            except Exception as exc:
                last_err = exc
                await asyncio.sleep(1.5 * (attempt + 1))
        raise RuntimeError(f"Completion failed after {retries} retries: {last_err}")
