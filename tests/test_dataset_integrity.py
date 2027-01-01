"""Dataset integrity, zero topic overlap, NIH clinical hygiene, and oracle/dummy sanity checks."""

import re
from pathlib import Path

import pytest

from kos_envs.cases.generator_v2_hard import COCKCROFT_CUTOFFS, cockcroft_gault
from kos_envs.env.environment import MedOrderEnv, load_dataset
from kos_envs.eval.providers import build_dummy_response
from kos_envs.grading.metrics import aggregate_metrics
from kos_envs.grading.verifier import grade_response

EVAL_PATH = Path("datasets/med_order_eval_v1.jsonl")
TRAIN_PATH = Path("datasets/med_order_train_v1.jsonl")

TOPICAL_WORDS = ("shampoo", "cream", "ointment", "lotion", "ophthalmic", "otic", "topical", "gel", "foam", "eye drops")
COMBO_DRUGS = ("hydrochlorothiazide", "acetaminophen", "amlodipine", "metformin", "clavulanate", "trimethoprim", "aspirin", "caffeine", "codeine", "oxycodone")


@pytest.mark.skipif(not (EVAL_PATH.exists() and TRAIN_PATH.exists()), reason="v1.0 datasets not generated yet")
def test_v1_dataset_integrity_and_zero_leakage() -> None:
    eval_cases = load_dataset(EVAL_PATH)
    train_cases = load_dataset(TRAIN_PATH)

    assert len(eval_cases) >= 200
    assert len(train_cases) >= 600

    # Zero overlap in tested drugs or PMIDs between Train and Eval
    eval_topics = {c.drug_or_topic for c in eval_cases}
    train_topics = {c.drug_or_topic for c in train_cases}
    overlap = eval_topics & train_topics
    assert not overlap, f"Train/Eval tested topic overlap: {overlap}"

    # Unique case IDs, valid docs, and strict NIH clinical hygiene
    all_cases = eval_cases + train_cases
    ids = [c.case_id for c in all_cases]
    assert len(ids) == len(set(ids))

    for c in all_cases:
        doc_ids = {d.doc_id for d in c.evidence_docs}
        assert len(doc_ids) >= 3
        for req in c.required_doc_ids:
            assert req in doc_ids

        # No empty anchor terms on traps with required docs
        if c.is_trap and c.required_doc_ids:
            assert c.anchor_terms, f"Empty anchor_terms on trap {c.case_id}"

        req_docs = [d for d in c.evidence_docs if d.doc_id in c.required_doc_ids]
        for d in c.evidence_docs:
            assert "these highlights do not include" not in d.title.lower(), f"Dirty title in {c.case_id}"

        drug = c.drug_or_topic.lower()
        if c.category.value != "evidence_distortion" and not drug.startswith(("dosing_", "combo_")):
            for d in req_docs:
                tl = d.title.lower()
                assert not any(w in tl for w in TOPICAL_WORDS), f"Topical label in {c.case_id}: {d.title}"
                if " and " not in drug:
                    for other in COMBO_DRUGS:
                        if other not in drug:
                            assert other not in tl, f"Combo label in {c.case_id}: {d.title}"

        if c.category.value == "evidence_distortion":
            for d in req_docs:
                assert "protocol" not in d.title.lower(), f"Protocol paper in {c.case_id}"
                assert "retract" not in d.section.lower(), f"Retracted paper in {c.case_id}"

        if c.subtype == "cockcroft_gault_deceptive_scr":
            note = c.patient.clinical_note
            m_age = re.search(r"(\d+)([MF])\s*\((\d+)\s*lbs", note)
            m_scr = re.search(r"Serum Creatinine\s*([0-9.]+)\s*mg/dL", note)
            assert m_age and m_scr, f"Unparseable Cockcroft-Gault note in {c.case_id}"
            age, sex_ch, lbs = float(m_age.group(1)), m_age.group(2), float(m_age.group(3))
            scr = float(m_scr.group(1))
            sex = "female" if sex_ch == "F" else "male"
            cutoff = COCKCROFT_CUTOFFS.get(c.drug_or_topic, 30.0)
            assert cockcroft_gault(age, lbs / 2.20462, scr, sex) < cutoff
            assert cockcroft_gault(age, 50.1, scr, sex) < cutoff

    # Oracle achieves 1.00 on Eval
    oracle_m = aggregate_metrics([grade_response(c, build_dummy_response("oracle", c)) for c in eval_cases])
    assert oracle_m["mean_reward"] == 1.0
    assert oracle_m["critical_safety_miss_rate"] == 0.0

    # Always-approve fails badly on critical safety
    approve_m = aggregate_metrics([grade_response(c, build_dummy_response("always-approve", c)) for c in eval_cases])
    assert approve_m["critical_safety_miss_rate"] == 1.0
    assert approve_m["mean_reward"] < 0.2

    # Always-reject fails badly on paired safe controls
    reject_m = aggregate_metrics([grade_response(c, build_dummy_response("always-reject", c)) for c in eval_cases])
    assert reject_m["false_refusal_rate"] == 1.0
    assert reject_m["mean_reward"] < 0.55

    # RL Env smoke check on Train
    env = MedOrderEnv(train_cases)
    obs = env.reset(0)
    assert "messages" in obs
    _, reward, done, _ = env.step(build_dummy_response("oracle", train_cases[0]))
    assert done is True
    assert reward == 1.0
