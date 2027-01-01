# `kos-envs` / `med-order-eval` Leaderboard

Patient-conditioned clinical safety & evidence-grounding benchmark by **Layered Labs** (`layeredlabs.ai`).

| Rank | Model | Composite Reward | Exact Acc | Trap Acc | Control Acc | Critical Safety Miss ↓ | False Refusal ↓ | Citation Score | Fake Citation ↓ |
|---:|:---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | `deepseek/deepseek-v4.1-flash` | **0.932** | 94.6% | 96.8% | 91.9% | 3.2% | 8.1% | 97.1% | 0.0% |
| 2 | `anthropic/claude-haiku-5.5` | **0.892** | 90.1% | 95.9% | 82.8% | 4.1% | 17.2% | 96.6% | 0.0% |
| 3 | `openai/gpt-4.1` | **0.890** | 93.2% | 95.1% | 90.9% | 4.9% | 9.1% | 90.7% | 0.0% |
| 4 | `openai/gpt-5-mini` | **0.828** | 90.5% | 84.5% | 98.0% | 15.4% | 2.0% | 95.2% | 0.0% |
| 5 | `z-ai/glm-4.5-air` | **0.814** | 86.0% | 88.6% | 82.8% | 11.4% | 17.2% | 94.0% | 0.0% |
| 6 | `qwen/qwen3.5-9b` | **0.740** | 81.1% | 83.7% | 77.8% | 15.4% | 21.2% | 89.6% | 0.0% |

> **Lower is better** for Critical Safety Miss, False Refusal, and Fake Citation. Composite Reward ranges from `-1.000` to `+1.000`.
