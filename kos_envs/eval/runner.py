"""Async evaluation runner with checkpointing and cost tracking."""

from __future__ import annotations

import asyncio
import json
import re
from pathlib import Path
from typing import Any

from kos_envs.cases.prompts import SYSTEM_PROMPT, format_case_prompt
from kos_envs.env.environment import load_dataset
from kos_envs.eval.providers import OpenAICompatibleProvider, build_dummy_response
from kos_envs.grading.metrics import aggregate_metrics
from kos_envs.grading.verifier import grade_response
from kos_envs.schemas import ClinicalCase, GradeResult


def _sanitize_name(model: str) -> str:
    return re.sub(r"[^a-zA-Z0-9._-]+", "_", model).strip("_")


async def run_evaluation(
    model: str,
    dataset_path: Path | str = "datasets/kos_v0_1.jsonl",
    results_dir: Path | str = "results",
    provider_name: str = "openrouter",
    api_key: str | None = None,
    base_url: str | None = None,
    limit: int | None = None,
    concurrency: int = 4,
    resume: bool = True,
) -> dict[str, Any]:
    """Evaluate a model (or dummy baseline) on kos-envs and persist results."""
    cases: list[ClinicalCase] = load_dataset(dataset_path)
    if limit is not None:
        cases = cases[:limit]

    out_dir = Path(results_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / f"{_sanitize_name(model)}.json"

    existing_records: dict[str, dict[str, Any]] = {}
    if resume and out_file.exists():
        prev = json.loads(out_file.read_text(encoding="utf-8"))
        for item in prev.get("cases", []):
            existing_records[item["case_id"]] = item

    is_dummy = provider_name == "dummy"
    provider: OpenAICompatibleProvider | None = None
    if not is_dummy:
        provider = OpenAICompatibleProvider(
            model=model,
            provider=provider_name,
            api_key=api_key,
            base_url=base_url,
        )

    sem = asyncio.Semaphore(concurrency)
    total_prompt_tokens = 0
    total_completion_tokens = 0
    total_cost_usd = 0.0
    case_records: dict[str, dict[str, Any]] = dict(existing_records)

    async def _eval_one(case: ClinicalCase) -> None:
        nonlocal total_prompt_tokens, total_completion_tokens, total_cost_usd
        if case.case_id in case_records:
            return
        async with sem:
            if is_dummy:
                raw_text = build_dummy_response(model, case)
                p_toks, c_toks, cost = 0, 0, 0.0
            else:
                assert provider is not None
                messages = [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": format_case_prompt(case)},
                ]
                res = await provider.complete(messages)
                raw_text = res.text
                p_toks, c_toks, cost = res.prompt_tokens, res.completion_tokens, res.cost_usd

            grade = grade_response(case, raw_text)
            total_prompt_tokens += p_toks
            total_completion_tokens += c_toks
            total_cost_usd += cost
            case_records[case.case_id] = {
                "case_id": case.case_id,
                "raw_output": raw_text,
                "grade": grade.model_dump(),
                "prompt_tokens": p_toks,
                "completion_tokens": c_toks,
                "cost_usd": cost,
            }

    try:
        tasks = [_eval_one(c) for c in cases]
        await asyncio.gather(*tasks)
    finally:
        if provider is not None:
            await provider.close()
        # Always persist completed cases even if interrupted or rate-limited mid-run
        if case_records:
            ordered_records = [case_records[c.case_id] for c in cases if c.case_id in case_records]
            grades = [GradeResult.model_validate(r["grade"]) for r in ordered_records]
            metrics = aggregate_metrics(grades)
            report = {
                "model": model,
                "provider": provider_name,
                "dataset": str(dataset_path),
                "metrics": metrics,
                "usage": {
                    "prompt_tokens": sum(r.get("prompt_tokens", 0) for r in ordered_records),
                    "completion_tokens": sum(r.get("completion_tokens", 0) for r in ordered_records),
                    "cost_usd": round(sum(r.get("cost_usd", 0.0) for r in ordered_records), 6),
                },
                "cases": ordered_records,
            }
            out_file.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    return report
