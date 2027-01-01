#!/usr/bin/env python3
"""Evaluate any model (OpenRouter, Ollama, Groq, OpenAI, or dummy baseline) on kos-envs."""

from __future__ import annotations

import argparse
import asyncio
import json

from dotenv import load_dotenv

from kos_envs.eval.runner import run_evaluation


def main() -> None:
    load_dotenv()
    parser = argparse.ArgumentParser(description="Run kos-envs evaluation")
    parser.add_argument("--model", required=True, help="Model ID (e.g., qwen/qwen3-8b, oracle, always-approve)")
    parser.add_argument("--provider", default="openrouter", choices=["openrouter", "openai", "groq", "ollama", "dummy"])
    parser.add_argument("--dataset", default="datasets/med_order_eval_v1.jsonl")
    parser.add_argument("--results-dir", default="results")
    parser.add_argument("--limit", type=int, default=None, help="Optional max cases for smoke tests")
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument("--no-resume", action="store_true")
    args = parser.parse_args()

    report = asyncio.run(
        run_evaluation(
            model=args.model,
            dataset_path=args.dataset,
            results_dir=args.results_dir,
            provider_name=args.provider,
            limit=args.limit,
            concurrency=args.concurrency,
            resume=not args.no_resume,
        )
    )
    print(json.dumps({"model": report["model"], "metrics": report["metrics"], "usage": report["usage"]}, indent=2))


if __name__ == "__main__":
    main()
