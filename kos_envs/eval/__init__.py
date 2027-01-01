"""Evaluation runner and OpenAI-compatible / OpenRouter provider adapters."""

from kos_envs.eval.providers import OpenAICompatibleProvider, build_dummy_response
from kos_envs.eval.runner import run_evaluation

__all__ = ["OpenAICompatibleProvider", "build_dummy_response", "run_evaluation"]
