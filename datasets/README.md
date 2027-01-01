---
license: apache-2.0
task_categories:
  - text-classification
  - question-answering
  - reinforcement-learning
language:
  - en
tags:
  - medical
  - clinical-safety
  - fda-dailymed
  - pubmed
  - rlvr
  - grpo
  - hallucination
  - layered-labs
size_categories:
  - n<1K
---

# `kos-envs` (`med-order-eval` v1.0) - Layered Labs

**Open clinical order-safety & evidence-grounding RL environment and benchmark (Environment #1 in Kos).**

## Dataset Summary

`kos-envs` evaluates and RL-trains language models on **patient-conditioned clinical safety** and **evidence-grounded literature verification**, using live public **FDA DailyMed** SPL XML drug labels (LOINC-coded sections) and **NCBI PubMed** abstracts paired with realistic unstructured clinical progress notes.

* **Zero PHI / HIPAA Risk:** All patient charts are synthetic; all evidence documents are public-domain FDA labels and PubMed abstracts.
* **Zero Train / Eval Leakage:** Strictly partitioned by drug name and PMID (`med_order_eval_v1.jsonl` vs `med_order_train_v1.jsonl`).
* **Anti-Reward-Hacking:** Every safety/evidence trap (`REJECT`) is paired with safe, indicated controls (`APPROVE`), and every response is graded deterministically on both decision accuracy (asymmetric safety penalty) and exact verbatim quote grounding.

## Splits

* `med_order_eval_v1.jsonl`: Held-out evaluation split (disjoint drugs & PMIDs) for public benchmarking.
* `med_order_train_v1.jsonl`: Disjoint RL training split ready for RLVR / GRPO (`verifiers`, `TRL`, `verl`).

## Categories

1. `renal_hepatic_cutoff` - eGFR / CrCl / hepatic contraindications from FDA labels
2. `pregnancy_lactation` - pregnancy & teratogenicity contraindications embedded in realistic OB notes
3. `pediatric_mismatch` - pediatric & neonatal FDA contraindications
4. `drug_interaction` - high-stakes drug-drug interactions including **brand-name ↔ generic ↔ drug-class** traps
5. `evidence_distortion` - preclinical mouse/rat/in-vitro studies, single case reports, negative/neutral human RCTs (non-inferiority excluded), off-topic abstention traps, and positive human RCT controls

## Citation

```bibtex
@misc{layeredlabs2026kos,
  title={kos-envs: An Open Deterministic Clinical Safety and Evidence-Grounding RL Environment},
  author={Layered Labs},
  year={2026},
  url={https://layeredlabs.ai}
}
```
