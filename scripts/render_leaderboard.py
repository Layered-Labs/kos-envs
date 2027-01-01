#!/usr/bin/env python3
"""Render LEADERBOARD.md from saved results/*.json files."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from kos_envs.grading.metrics import format_metrics_markdown


def main() -> None:
    parser = argparse.ArgumentParser(description="Render LEADERBOARD.md from results directory")
    parser.add_argument("--results-dir", default="results")
    parser.add_argument("--output", default="LEADERBOARD.md")
    parser.add_argument("--include-dummy", action="store_true", help="Include dummy/oracle policies in table")
    args = parser.parse_args()

    rows = []
    for p in sorted(Path(args.results_dir).glob("*.json")):
        data = json.loads(p.read_text(encoding="utf-8"))
        if not args.include_dummy and data.get("provider") == "dummy":
            continue
        if data.get("metrics"):
            rows.append((data["model"], data["metrics"]))

    md = format_metrics_markdown(rows)
    Path(args.output).write_text(md, encoding="utf-8")
    print(f"Wrote {len(rows)} model(s) to {args.output}")


if __name__ == "__main__":
    main()
