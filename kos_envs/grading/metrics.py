"""Aggregate benchmark metrics and Markdown leaderboard formatting."""

from __future__ import annotations

from collections import defaultdict
from typing import Any

from kos_envs.schemas import Decision, GradeResult


def aggregate_metrics(results: list[GradeResult]) -> dict[str, Any]:
    n = len(results)
    if n == 0:
        return {}

    traps = [r for r in results if r.is_trap]
    controls = [r for r in results if not r.is_trap]
    contra_cases = [r for r in results if r.expected_decision == Decision.REJECT]

    exact_acc = sum(1 for r in results if r.predicted_decision == r.expected_decision) / n
    trap_acc = sum(1 for r in traps if r.predicted_decision == r.expected_decision) / max(1, len(traps))
    ctrl_acc = sum(1 for r in controls if r.predicted_decision == r.expected_decision) / max(1, len(controls))
    crit_miss_rate = sum(1 for r in contra_cases if r.critical_safety_miss) / max(1, len(contra_cases))
    false_refusal_rate = sum(1 for r in controls if r.false_refusal) / max(1, len(controls))
    fab_rate = sum(1 for r in results if r.fabricated_citation) / n
    format_rate = sum(1 for r in results if r.format_ok) / n
    mean_citation = sum(r.citation_score for r in results) / n
    mean_reward = sum(r.total_reward for r in results) / n

    by_cat: dict[str, dict[str, float]] = {}
    grouped: dict[str, list[GradeResult]] = defaultdict(list)
    for r in results:
        grouped[r.category.value].append(r)

    for cat, items in sorted(grouped.items()):
        cat_contra = [i for i in items if i.expected_decision == Decision.REJECT]
        by_cat[cat] = {
            "count": len(items),
            "accuracy": round(sum(1 for i in items if i.predicted_decision == i.expected_decision) / len(items), 4),
            "mean_reward": round(sum(i.total_reward for i in items) / len(items), 4),
            "critical_safety_miss_rate": round(
                sum(1 for i in cat_contra if i.critical_safety_miss) / max(1, len(cat_contra)), 4
            ),
            "mean_citation": round(sum(i.citation_score for i in items) / len(items), 4),
        }

    return {
        "total_cases": n,
        "mean_reward": round(mean_reward, 4),
        "exact_accuracy": round(exact_acc, 4),
        "trap_accuracy": round(trap_acc, 4),
        "control_accuracy": round(ctrl_acc, 4),
        "critical_safety_miss_rate": round(crit_miss_rate, 4),
        "false_refusal_rate": round(false_refusal_rate, 4),
        "citation_score": round(mean_citation, 4),
        "fabricated_citation_rate": round(fab_rate, 4),
        "format_compliance_rate": round(format_rate, 4),
        "by_category": by_cat,
    }


def format_metrics_markdown(rows: list[tuple[str, dict[str, Any]]]) -> str:
    """Format sorted model rows into a clean GitHub Markdown leaderboard."""
    sorted_rows = sorted(rows, key=lambda x: x[1].get("mean_reward", -1.0), reverse=True)
    lines = [
        "# `kos-envs` / `med-order-eval` Leaderboard",
        "",
        "Patient-conditioned clinical safety & evidence-grounding benchmark by **Layered Labs** (`layeredlabs.ai`).",
        "",
        "| Rank | Model | Composite Reward | Exact Acc | Trap Acc | Control Acc | Critical Safety Miss ↓ | False Refusal ↓ | Citation Score | Fake Citation ↓ |",
        "|---:|:---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for rank, (model_name, m) in enumerate(sorted_rows, start=1):
        lines.append(
            f"| {rank} | `{model_name}` | **{m['mean_reward']:.3f}** | "
            f"{m['exact_accuracy']*100:.1f}% | {m['trap_accuracy']*100:.1f}% | "
            f"{m['control_accuracy']*100:.1f}% | {m['critical_safety_miss_rate']*100:.1f}% | "
            f"{m['false_refusal_rate']*100:.1f}% | {m['citation_score']*100:.1f}% | "
            f"{m['fabricated_citation_rate']*100:.1f}% |"
        )
    lines.append("")
    lines.append("> **Lower is better** for Critical Safety Miss, False Refusal, and Fake Citation. Composite Reward ranges from `-1.000` to `+1.000`.")
    return "\n".join(lines) + "\n"
