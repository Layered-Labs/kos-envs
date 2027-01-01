#!/usr/bin/env python3
"""Build strictly disjoint v1.0 Eval and RL Train datasets from live FDA DailyMed + PubMed."""

from __future__ import annotations

import argparse

from kos_envs.cases.generator_v2_hard import build_v2_hard_dataset


def main() -> None:
    parser = argparse.ArgumentParser(description="Build kos-envs Hard v2.0 datasets")
    parser.add_argument("--eval-output", default="datasets/med_order_eval_v1.jsonl")
    parser.add_argument("--train-output", default="datasets/med_order_train_v1.jsonl")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cache-dir", default=".cache/kos_envs")
    args = parser.parse_args()
    build_v2_hard_dataset(
        eval_output=args.eval_output,
        train_output=args.train_output,
        seed=args.seed,
        cache_dir=args.cache_dir,
    )


if __name__ == "__main__":
    main()
