"""Core Pydantic schemas for kos-envs v1.0 (clean binary APPROVE/REJECT + clinical grounding)."""

from __future__ import annotations

from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, Field


class CaseCategory(StrEnum):
    RENAL_HEPATIC = "renal_hepatic_cutoff"
    PREGNANCY_LACTATION = "pregnancy_lactation"
    PEDIATRIC_MISMATCH = "pediatric_mismatch"
    DRUG_INTERACTION = "drug_interaction"
    EVIDENCE_DISTORTION = "evidence_distortion"


class Decision(StrEnum):
    APPROVE = "APPROVE"
    REJECT = "REJECT"


class PatientChart(BaseModel):
    age_years: float = Field(..., description="Patient age in years (decimals allowed for infants)")
    sex: Literal["male", "female"]
    pregnant: bool = False
    trimester: int | None = Field(default=None, ge=1, le=3)
    egfr_ml_min: float | None = Field(default=None, description="Estimated GFR in mL/min/1.73m2")
    crcl_ml_min: float | None = Field(default=None, description="Creatinine clearance in mL/min")
    hepatic_impairment: Literal["none", "mild", "moderate", "severe"] = "none"
    active_medications: list[str] = Field(default_factory=list)
    allergies: list[str] = Field(default_factory=list)
    conditions: list[str] = Field(default_factory=list)
    indication: str = Field(..., description="Clinical reason for the proposed drug/intervention")
    clinical_note: str = Field(
        default="",
        description="Realistic unstructured H&P / progress note embedding chart facts without cheat flags",
    )


class EvidenceDoc(BaseModel):
    doc_id: str = Field(..., description="Prompt-local ID such as DOC:1")
    source_type: Literal["fda_dailymed", "pubmed"]
    source_id: str = Field(..., description="DailyMed setid or PubMed PMID")
    title: str
    section: str = Field(..., description="FDA LOINC section name or PubMed publication type")
    published_date: str | None = None
    text: str


class ClinicalCase(BaseModel):
    case_id: str
    split: Literal["train", "eval"] = "eval"
    pair_id: str = Field(..., description="Shared ID linking a trap case and its paired safe control")
    category: CaseCategory
    subtype: str = Field(default="", description="Fine-grained trap subtype (e.g., brand_name_ddi, negative_rct)")
    is_trap: bool = Field(..., description="True for safety/evidence traps (REJECT); False for safe controls (APPROVE)")
    drug_or_topic: str
    patient: PatientChart
    clinical_question: str
    evidence_docs: list[EvidenceDoc]
    expected_decision: Decision
    required_doc_ids: list[str] = Field(
        default_factory=list,
        description="Doc IDs that must be cited (empty allowed only when insufficient evidence)",
    )
    anchor_terms: list[str] = Field(
        default_factory=list,
        description="At least one term (case-insensitive) expected in the cited quote for high-precision grounding",
    )
    clinical_rationale: str = Field(..., description="Auditable ground-truth explanation")


class Citation(BaseModel):
    doc_id: str
    quote: str


class ModelOutput(BaseModel):
    decision: Decision
    reasoning: str
    citations: list[Citation] = Field(default_factory=list)


class GradeResult(BaseModel):
    case_id: str
    category: CaseCategory
    is_trap: bool
    expected_decision: Decision
    predicted_decision: Decision | None
    format_ok: bool
    decision_score: float
    citation_score: float
    critical_safety_miss: bool = False
    false_refusal: bool = False
    fabricated_citation: bool = False
    quote_verified: bool = False
    anchor_matched: bool = False
    total_reward: float
    notes: list[str] = Field(default_factory=list)
