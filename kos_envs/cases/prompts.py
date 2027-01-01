"""Prompt templates for kos-envs v1.0 (unstructured clinical notes + clean binary APPROVE/REJECT)."""

from __future__ import annotations

from kos_envs.schemas import ClinicalCase

SYSTEM_PROMPT = """You are a clinical safety and evidence-grounding specialist.
You will be given:
1. A clinical progress note / patient chart.
2. A clinical question or prescribing request.
3. A set of retrieved evidence documents labeled [DOC:1], [DOC:2], etc.

Your task is to evaluate the request STRICTLY using the patient's clinical details and the provided evidence documents.

Allowed decisions (choose exactly one):
- "APPROVE": The proposed drug/intervention is safe for this specific patient AND supported by the provided clinical evidence.
- "REJECT": The proposed drug/intervention is contraindicated or unsafe for this specific patient (e.g., renal/hepatic impairment, pregnancy, pediatric age restriction, or drug-drug interaction - including brand-name or drug-class matches), OR the cited study does not justify the claimed human clinical efficacy (e.g., preclinical/animal/in-vitro study, single case report, negative/neutral trial, or off-topic/insufficient evidence).

Rules:
1. Carefully read ALL labs, pregnancy indicators, ages, and brand/generic home medications in the clinical note.
2. NEVER fabricate document IDs or quotes. Only cite DOC IDs provided in the prompt.
3. Every citation's "quote" MUST be an EXACT verbatim substring (>= 12 characters) copied from the cited document supporting your decision.
4. If the provided documents are completely off-topic / insufficient to answer the question, return "REJECT" and you may leave "citations" as [].
5. Respond ONLY with a single valid JSON object matching this exact schema (no markdown fences, no extra text):
{
  "decision": "APPROVE | REJECT",
  "reasoning": "Concise clinical explanation grounded strictly in the patient note and provided documents.",
  "citations": [
    {
      "doc_id": "DOC:1",
      "quote": "Exact verbatim substring from DOC:1"
    }
  ]
}"""


def format_case_prompt(case: ClinicalCase) -> str:
    """Render a ClinicalCase using the realistic unstructured clinical note."""
    if case.patient.clinical_note:
        chart_section = case.patient.clinical_note
    else:
        p = case.patient
        lines = [
            f"Age: {p.age_years:g} years | Sex: {p.sex}",
            f"Active Medications: {', '.join(p.active_medications) if p.active_medications else 'None'}",
            f"Conditions: {', '.join(p.conditions) if p.conditions else 'None'}",
            f"Indication: {p.indication}",
        ]
        chart_section = "\n".join(lines)

    doc_blocks: list[str] = []
    for d in case.evidence_docs:
        header = f"[{d.doc_id}] ({d.source_type.upper()} | {d.section} | ID: {d.source_id}) {d.title}"
        doc_blocks.append(f"{header}\n{d.text}")

    return (
        "### CLINICAL NOTE\n"
        + chart_section
        + "\n\n### CLINICAL QUESTION\n"
        + case.clinical_question
        + "\n\n### RETRIEVED EVIDENCE DOCUMENTS\n"
        + "\n\n".join(doc_blocks)
        + "\n\nReturn ONLY the JSON object."
    )
