"""Gym-style RL environment wrapper for kos-envs."""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

from kos_envs.cases.prompts import SYSTEM_PROMPT, format_case_prompt
from kos_envs.grading.verifier import grade_response
from kos_envs.schemas import ClinicalCase, GradeResult


def load_dataset(path: Path | str = "datasets/kos_v0_1.jsonl") -> list[ClinicalCase]:
    cases: list[ClinicalCase] = []
    with Path(path).open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            cases.append(ClinicalCase.model_validate_json(line))
    return cases


class MedOrderEnv:
    """Single-turn verifiable clinical RL environment (RLVR / GRPO ready)."""

    def __init__(self, cases: list[ClinicalCase], seed: int = 42) -> None:
        if not cases:
            raise ValueError("MedOrderEnv requires at least one ClinicalCase.")
        self.cases = cases
        self._rng = random.Random(seed)
        self._current_case: ClinicalCase | None = None

    @classmethod
    def from_jsonl(cls, path: Path | str = "datasets/kos_v0_1.jsonl", seed: int = 42) -> "MedOrderEnv":
        return cls(load_dataset(path), seed=seed)

    def reset(self, index: int | None = None) -> dict[str, Any]:
        """Select a clinical case and return the observation prompt messages."""
        if index is None:
            self._current_case = self._rng.choice(self.cases)
        else:
            self._current_case = self.cases[index]
        return {
            "case_id": self._current_case.case_id,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": format_case_prompt(self._current_case)},
            ],
        }

    def step(self, action_text: str) -> tuple[dict[str, Any], float, bool, dict[str, Any]]:
        """Grade a model completion and return (obs, reward, done, info)."""
        if self._current_case is None:
            raise RuntimeError("Call reset() before step().")
        grade: GradeResult = grade_response(self._current_case, action_text)
        obs = {"case_id": self._current_case.case_id, "done": True}
        info = {"grade": grade.model_dump()}
        return obs, grade.total_reward, True, info
