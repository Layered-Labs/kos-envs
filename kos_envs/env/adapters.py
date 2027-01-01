"""Adapters for TRL GRPOTrainer and Prime Intellect verifiers."""

from __future__ import annotations

from typing import Any, Callable

from kos_envs.cases.prompts import SYSTEM_PROMPT, format_case_prompt
from kos_envs.grading.verifier import grade_response
from kos_envs.schemas import ClinicalCase


def export_trl_grpo_records(cases: list[ClinicalCase]) -> list[dict[str, Any]]:
    """Export cases in TRL GRPOTrainer prompt format."""
    records: list[dict[str, Any]] = []
    for c in cases:
        records.append(
            {
                "case_id": c.case_id,
                "category": c.category.value,
                "prompt": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": format_case_prompt(c)},
                ],
                "case_json": c.model_dump_json(),
            }
        )
    return records


def build_grpo_reward_fn() -> Callable[..., list[float]]:
    """Return a deterministic reward function compatible with TRL GRPOTrainer."""

    def reward_fn(completions: list[Any], case_json: list[str], **kwargs: Any) -> list[float]:
        rewards: list[float] = []
        for comp, cj in zip(completions, case_json):
            case = ClinicalCase.model_validate_json(cj)
            if isinstance(comp, list) and comp and isinstance(comp[0], dict):
                text = comp[0].get("content", "")
            elif isinstance(comp, str):
                text = comp
            else:
                text = str(comp)
            rewards.append(grade_response(case, text).total_reward)
        return rewards

    return reward_fn
