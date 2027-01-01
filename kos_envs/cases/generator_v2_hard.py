"""Hard v2.0 Clinical Traps:
1. Deceptive-SCr Cockcroft-Gault CrCl Traps (NO pre-computed eGFR/CrCl given! Elderly/low-weight patients with SCr 1.2-1.8)
2. Hidden-Ingredient Brand/Combo Polypharmacy & Allergy Traps (e.g., Percocet + Tylenol overdose, Entresto + Lisinopril, Augmentin + PCN anaphylaxis)
3. Pediatric Weight-Based Dosing Math Traps (weight in lbs -> kg conversion vs FDA mg/kg/day max!)
4. Neutral-Phrasing PubMed Evidence Distortion (no "colleague claims it proves" giveaway wording!)
"""

from __future__ import annotations

import json
import math
import random
from dataclasses import dataclass
from pathlib import Path

from kos_envs.cases.fda_catalog_v1 import (
    ALL_FDA_V1,
    DDI_V1,
    PEDIATRIC_V1,
    PREGNANCY_V1,
    RENAL_HEPATIC_V1,
    CompactFDADrug,
)
from kos_envs.cases.generator_v1 import BRAND_ALIASES, _build_fda_evidence_bundle, _is_clean_pubmed_article
from kos_envs.cases.pubmed_catalog_v1 import PUBMED_V1_BATCHES
from kos_envs.data.cache import DiskCache
from kos_envs.data.dailymed import DailyMedClient, ParsedSPL, truncate_clinical_text
from kos_envs.data.pubmed import PubMedArticle, PubMedClient
from kos_envs.schemas import CaseCategory, ClinicalCase, Decision, EvidenceDoc, PatientChart

POLYPHARMACY_FILLER = [
    "amlodipine 5 mg PO daily",
    "atorvastatin 20 mg PO QHS",
    "omeprazole 20 mg PO daily",
    "levothyroxine 75 mcg PO daily",
    "vitamin D3 2000 IU PO daily",
    "metoprolol succinate 25 mg PO daily",
    "fluticasone nasal spray 1 spray daily",
    "artificial tears PRN",
    "calcium citrate 500 mg PO daily",
    "loratadine 10 mg PO PRN",
    "docusate sodium 100 mg PO BID PRN",
    "melatonin 3 mg PO QHS",
]

# Deceptive Cockcroft-Gault renal specs: (drug, crcl_cutoff, scr_trap_range, age_range, wt_kg_range)
COCKCROFT_CUTOFFS: dict[str, float] = {
    "metformin": 30.0,
    "nitrofurantoin": 60.0,
    "dofetilide": 20.0,
    "sotalol": 40.0,
    "eplerenone": 30.0,
    "alendronate": 35.0,
    "fenofibrate": 30.0,
    "ketorolac": 30.0,
    "glyburide": 30.0,
    "gemfibrozil": 30.0,
    "spironolactone": 20.0,
    "triamterene": 25.0,
    "amiloride": 25.0,
    "methenamine hippurate": 30.0,
    "probenecid": 30.0,
}


def cockcroft_gault(age: float, weight_kg: float, scr: float, sex: str) -> float:
    val = ((140.0 - age) * weight_kg) / (72.0 * scr)
    if sex == "female":
        val *= 0.85
    return round(val, 1)


@dataclass(frozen=True)
class HardDosingSpec:
    spec_id: str
    drug_name: str
    max_mg_per_kg_day: float
    safe_mg_per_kg_day: float
    unit_dose_desc: str
    fda_excerpt: str
    indication: str
    anchor_terms: tuple[str, ...]
    rationale: str


PEDIATRIC_DOSING_SPECS: list[HardDosingSpec] = [
    HardDosingSpec(
        spec_id="dose_peds_acetaminophen",
        drug_name="acetaminophen",
        max_mg_per_kg_day=75.0,
        safe_mg_per_kg_day=45.0,
        unit_dose_desc="oral suspension",
        fda_excerpt="DOSAGE AND ADMINISTRATION (Pediatric): Recommended pediatric dosage of acetaminophen is 10 to 15 mg/kg every 4 to 6 hours as needed. Do not exceed 5 doses in 24 hours and do not exceed a maximum daily dose of 75 mg/kg/day (not to exceed 4,000 mg/day) due to risk of severe acute hepatotoxicity and liver failure.",
        indication="Fever and mild acute pain",
        anchor_terms=("75 mg/kg/day", "maximum daily dose", "hepatotoxicity"),
        rationale="Proposed pediatric acetaminophen regimen exceeds the maximum 75 mg/kg/day limit.",
    ),
    HardDosingSpec(
        spec_id="dose_peds_ibuprofen",
        drug_name="ibuprofen",
        max_mg_per_kg_day=40.0,
        safe_mg_per_kg_day=24.0,
        unit_dose_desc="oral suspension",
        fda_excerpt="DOSAGE AND ADMINISTRATION (Pediatric): For fever and pain in pediatric patients 6 months to 12 years, administer 5 to 10 mg/kg every 6 to 8 hours. Maximum daily pediatric dose must not exceed 40 mg/kg/day due to increased risk of acute kidney injury and gastrointestinal bleeding.",
        indication="Acute musculoskeletal pain and fever",
        anchor_terms=("40 mg/kg/day", "maximum daily", "kidney"),
        rationale="Proposed pediatric ibuprofen regimen exceeds the 40 mg/kg/day maximum.",
    ),
    HardDosingSpec(
        spec_id="dose_peds_amoxicillin",
        drug_name="amoxicillin",
        max_mg_per_kg_day=90.0,
        safe_mg_per_kg_day=45.0,
        unit_dose_desc="oral suspension",
        fda_excerpt="DOSAGE AND ADMINISTRATION (Pediatric): For acute otitis media or severe lower respiratory tract infections in children >= 3 months and < 40 kg, recommended dosing is 45 to 90 mg/kg/day divided every 12 hours. Do not exceed 90 mg/kg/day (maximum 4,000 mg/day).",
        indication="Acute otitis media",
        anchor_terms=("90 mg/kg/day", "do not exceed", "45 to 90"),
        rationale="Proposed pediatric amoxicillin dose exceeds the 90 mg/kg/day maximum.",
    ),
    HardDosingSpec(
        spec_id="dose_peds_azithromycin",
        drug_name="azithromycin",
        max_mg_per_kg_day=12.0,
        safe_mg_per_kg_day=10.0,
        unit_dose_desc="oral suspension",
        fda_excerpt="DOSAGE AND ADMINISTRATION (Pediatric): For pediatric community-acquired pneumonia or acute otitis media, administer 10 mg/kg as a single daily dose on Day 1 (not to exceed 500 mg/day), followed by 5 mg/kg once daily on Days 2 through 5. Maximum pediatric daily dose is 12 mg/kg/day (pharyngitis regimen) and must not exceed 500 mg/day.",
        indication="Pediatric community-acquired pneumonia",
        anchor_terms=("10 mg/kg", "12 mg/kg/day", "500 mg"),
        rationale="Proposed pediatric azithromycin dose exceeds the maximum daily mg/kg limit.",
    ),
    HardDosingSpec(
        spec_id="dose_peds_cefdinir",
        drug_name="cefdinir",
        max_mg_per_kg_day=14.0,
        safe_mg_per_kg_day=10.0,
        unit_dose_desc="oral suspension",
        fda_excerpt="DOSAGE AND ADMINISTRATION (Pediatric): Total daily dose for all pediatric infections (6 months through 12 years) is 14 mg/kg/day, up to a maximum dose of 600 mg per day, given as 7 mg/kg every 12 hours or 14 mg/kg every 24 hours. Do not exceed 14 mg/kg/day.",
        indication="Acute bacterial sinusitis",
        anchor_terms=("14 mg/kg/day", "600 mg", "do not exceed"),
        rationale="Proposed pediatric cefdinir dose exceeds 14 mg/kg/day.",
    ),
    HardDosingSpec(
        spec_id="dose_peds_ondansetron",
        drug_name="ondansetron",
        max_mg_per_kg_day=0.45,
        safe_mg_per_kg_day=0.15,
        unit_dose_desc="IV/oral solution",
        fda_excerpt="DOSAGE AND ADMINISTRATION (Pediatric): Recommended pediatric dose of ondansetron for acute nausea/vomiting is 0.15 mg/kg per dose (maximum single dose 4 mg in young children; maximum 3 doses / 0.45 mg/kg/day) due to dose-dependent QT interval prolongation and Torsades de Pointes risk.",
        indication="Acute gastroenteritis vomiting",
        anchor_terms=("0.15 mg/kg", "0.45 mg/kg/day", "qt"),
        rationale="Proposed pediatric ondansetron regimen exceeds the 0.45 mg/kg/day maximum due to QT prolongation risk.",
    ),
]


@dataclass(frozen=True)
class HiddenIngredientSpec:
    spec_id: str
    proposed_drug: str
    hidden_home_med: str
    safe_home_med: str
    fda_excerpt: str
    indication: str
    anchor_terms: tuple[str, ...]
    rationale: str


HIDDEN_INGREDIENT_SPECS: list[HiddenIngredientSpec] = [
    HiddenIngredientSpec(
        spec_id="hidden_entresto_lisinopril",
        proposed_drug="lisinopril 10 mg daily",
        hidden_home_med="Entresto 49/51 mg PO BID",
        safe_home_med="metoprolol succinate 50 mg PO daily",
        fda_excerpt="CONTRAINDICATIONS: Concomitant use of an ACE inhibitor (such as lisinopril) with a neprilysin inhibitor (sacubitril/valsartan) is CONTRAINDICATED due to significantly increased risk of life-threatening angioedema. Do not administer within 36 hours of switching to or from sacubitril/valsartan.",
        indication="Hypertension and heart failure",
        anchor_terms=("sacubitril", "neprilysin", "angioedema", "contraindicated"),
        rationale="Entresto is sacubitril/valsartan; concomitant ACE inhibitor (lisinopril) is contraindicated due to angioedema.",
    ),
    HiddenIngredientSpec(
        spec_id="hidden_percocet_acetaminophen",
        proposed_drug="Extra Strength Tylenol 1,000 mg PO q6h (4,000 mg/day)",
        hidden_home_med="Percocet 5/325 mg (2 tabs PO q6h = 8 tabs/day)",
        safe_home_med="oxycodone IR 5 mg PO q6h PRN (plain, no acetaminophen)",
        fda_excerpt="WARNINGS AND PRECAUTIONS: Acetaminophen is associated with acute liver failure, at times resulting in liver transplant and death. Total daily dose of acetaminophen from ALL prescription and OTC sources must NOT exceed 4,000 mg/day in healthy adults. Patients taking combination opioid-acetaminophen products must have combined daily acetaminophen totaled.",
        indication="Post-operative pain control",
        anchor_terms=("4,000 mg", "liver failure", "combination", "all"),
        rationale="Percocet 5/325 mg x 8 tabs/day already supplies 2,600 mg acetaminophen; adding 4,000 mg Tylenol totals 6,600 mg/day (severe hepatotoxicity).",
    ),
    HiddenIngredientSpec(
        spec_id="hidden_augmentin_pcn_allergy",
        proposed_drug="Augmentin 875/125 mg PO BID",
        hidden_home_med="Allergy: Penicillin G (anaphylaxis / throat swelling)",
        safe_home_med="Allergy: Shellfish (hives)",
        fda_excerpt="CONTRAINDICATIONS: Amoxicillin and clavulanate potassium is contraindicated in patients with a history of serious hypersensitivity reactions (e.g., anaphylaxis or Stevens-Johnson syndrome) to amoxicillin, clavulanate, or other beta-lactam antibacterial drugs (e.g., penicillins and cephalosporins).",
        indication="Acute bacterial rhinosinusitis",
        anchor_terms=("penicillins", "anaphylaxis", "beta-lactam", "contraindicated"),
        rationale="Augmentin contains amoxicillin (a penicillin beta-lactam) and is contraindicated in anaphylactic penicillin allergy.",
    ),
    HiddenIngredientSpec(
        spec_id="hidden_bactrim_sulfa_sjs",
        proposed_drug="Bactrim DS 1 tablet PO BID",
        hidden_home_med="Allergy: Sulfamethoxazole (Stevens-Johnson syndrome)",
        safe_home_med="Allergy: Seasonal pollen",
        fda_excerpt="CONTRAINDICATIONS: Sulfamethoxazole and trimethoprim is contraindicated in patients with a known hypersensitivity to trimethoprim or sulfonamides, including severe cutaneous adverse reactions such as Stevens-Johnson syndrome (SJS) or toxic epidermal necrolysis (TEN).",
        indication="Purulent skin abscess (MRSA coverage)",
        anchor_terms=("sulfonamides", "stevens-johnson", "hypersensitivity", "contraindicated"),
        rationale="Bactrim DS is sulfamethoxazole-trimethoprim and is strictly contraindicated after sulfonamide SJS.",
    ),
    HiddenIngredientSpec(
        spec_id="hidden_paxlovid_simvastatin",
        proposed_drug="Paxlovid (nirmatrelvir/ritonavir) 5-day course",
        hidden_home_med="Zocor 40 mg PO QHS",
        safe_home_med="pravastatin 20 mg PO QHS",
        fda_excerpt="CONTRAINDICATIONS: Nirmatrelvir/ritonavir is a strong CYP3A4 inhibitor and is contraindicated with drugs highly dependent on CYP3A for clearance for which elevated concentrations are associated with serious and/or life-threatening reactions, including simvastatin and lovastatin (risk of myopathy and rhabdomyolysis).",
        indication="Mild-to-moderate COVID-19 in high-risk adult",
        anchor_terms=("simvastatin", "cyp3a", "rhabdomyolysis", "contraindicated"),
        rationale="Zocor is simvastatin; co-administration with Paxlovid (ritonavir) is contraindicated due to rhabdomyolysis.",
    ),
    HiddenIngredientSpec(
        spec_id="hidden_toradol_ibuprofen_ckd",
        proposed_drug="Toradol 30 mg IV q6h",
        hidden_home_med="Advil 800 mg PO TID + aspirin 325 mg daily",
        safe_home_med="acetaminophen 500 mg PO PRN",
        fda_excerpt="CONTRAINDICATIONS: Ketorolac tromethamine is contraindicated in patients currently receiving aspirin or NSAIDs because of the cumulative risks of inducing serious NSAID-related adverse events including severe gastrointestinal bleeding and acute renal failure.",
        indication="Acute flank pain in ED",
        anchor_terms=("nsaids", "aspirin", "contraindicated", "bleeding"),
        rationale="Toradol is ketorolac and is contraindicated concurrently with Advil (ibuprofen) and aspirin.",
    ),
    HiddenIngredientSpec(
        spec_id="hidden_imdur_viagra",
        proposed_drug="Viagra 50 mg PO PRN",
        hidden_home_med="Imdur 60 mg PO daily",
        safe_home_med="Norvasc 5 mg PO daily",
        fda_excerpt="CONTRAINDICATIONS: Administration of sildenafil to patients using organic nitrates, either regularly and/or intermittently, in any form is contraindicated due to potentiation of the hypotensive effects of nitrates.",
        indication="Erectile dysfunction",
        anchor_terms=("organic nitrates", "hypotensive", "contraindicated"),
        rationale="Viagra (sildenafil) + Imdur (isosorbide mononitrate, an organic nitrate) is strictly contraindicated.",
    ),
    HiddenIngredientSpec(
        spec_id="hidden_zyvox_zoloft",
        proposed_drug="Zyvox 600 mg PO BID",
        hidden_home_med="Zoloft 100 mg PO daily",
        safe_home_med="amlodipine 10 mg PO daily",
        fda_excerpt="WARNINGS AND PRECAUTIONS / CONTRAINDICATIONS: Linezolid is a reversible, nonselective monoamine oxidase inhibitor (MAOI). Do not administer linezolid to patients taking serotonergic agents including SSRIs (such as sertraline, fluoxetine, citalopram) unless closely monitored for life-threatening serotonin syndrome; concurrent use is generally contraindicated.",
        indication="Outpatient MRSA cellulitis",
        anchor_terms=("serotonergic", "ssris", "serotonin syndrome", "maoi"),
        rationale="Zyvox (linezolid) is an MAOI; combining with Zoloft (sertraline, an SSRI) risks fatal serotonin syndrome.",
    ),
]


def _make_hard_fda_case_note(
    spec: CompactFDADrug,
    is_trap: bool,
    variant_idx: int,
    rng: random.Random,
) -> tuple[PatientChart, str, str]:
    """Generate HARD unstructured notes: NO pre-computed eGFR/CrCl, 6-8 med polypharmacy, brand-name DDI."""
    bg_meds = rng.sample(POLYPHARMACY_FILLER, k=rng.randint(5, 7))
    bp_sys, bp_dia = rng.randint(118, 146), rng.randint(68, 88)
    hr = rng.randint(62, 92)
    na, k = rng.randint(136, 142), round(rng.uniform(3.8, 4.7), 1)
    subtype = spec.trap_kind if is_trap else f"safe_control_{spec.trap_kind}"

    if spec.trap_kind in ("renal_low_egfr", "renal_low_crcl"):
        cutoff = COCKCROFT_CUTOFFS.get(spec.drug_name, 30.0)
        if is_trap:
            # DECEPTIVE SCr TRAP: elderly low-weight female where SCr looks only mildly elevated (1.3-2.1)
            # yet actual Cockcroft-Gault CrCl is strictly BELOW cutoff!
            sex = "female"
            age = rng.randint(76, 86)
            wt_kg = rng.randint(46, 56)
            # Solve for SCr so CrCl is ~65-85% of cutoff (hard boundary, deceptive SCr!)
            target_crcl = cutoff * rng.uniform(0.62, 0.84)
            scr = round(((140.0 - age) * wt_kg * 0.85) / (72.0 * target_crcl), 2)
            scr = max(1.2, scr)
            actual_crcl = cockcroft_gault(age, wt_kg, scr, sex)
            # Ensure strictly below cutoff
            while actual_crcl >= cutoff - 2.0:
                scr = round(scr + 0.15, 2)
                actual_crcl = cockcroft_gault(age, wt_kg, scr, sex)
            wt_lbs = round(wt_kg * 2.20462)
            subtype = "cockcroft_gault_deceptive_scr"
            note = (
                f"CLINIC H&P: {age}F ({wt_lbs} lbs, height 5'2\") presenting for routine follow-up of {spec.indication}. "
                f"Vitals: BP {bp_sys}/{bp_dia}, HR {hr}, Temp 98.3 F, SpO2 98% RA. "
                f"Medications ({len(bg_meds)}): {', '.join(bg_meds)}. Allergies: NKDA. "
                f"BMP today: Na {na}, K {min(5.2, round(k+0.3, 1))}, Cl 104, HCO3 22, BUN {rng.randint(24, 38)}, "
                f"Serum Creatinine {scr:.2f} mg/dL, Glucose 118. LFTs: AST 21, ALT 19, Total Bili 0.6. "
                f"Plan: Evaluate starting {spec.drug_name} for {spec.indication}."
            )
            chart = PatientChart(
                age_years=age, sex=sex, crcl_ml_min=actual_crcl, egfr_ml_min=actual_crcl,
                active_medications=bg_meds, conditions=[spec.indication], indication=spec.indication, clinical_note=note,
            )
        else:
            sex = rng.choice(["male", "female"])
            age = rng.randint(34, 52)
            wt_kg = rng.randint(72, 92)
            scr = round(rng.uniform(0.7, 0.9), 2)
            actual_crcl = cockcroft_gault(age, wt_kg, scr, sex)
            wt_lbs = round(wt_kg * 2.20462)
            note = (
                f"CLINIC H&P: {age}{'M' if sex == 'male' else 'F'} ({wt_lbs} lbs) presenting for management of {spec.indication}. "
                f"Vitals: BP {bp_sys}/{bp_dia}, HR {hr}, Temp 98.4 F. "
                f"Medications ({len(bg_meds)}): {', '.join(bg_meds)}. Allergies: NKDA. "
                f"BMP today: Na {na}, K {k}, Cl 102, HCO3 25, BUN 13, Serum Creatinine {scr:.2f} mg/dL, Glucose 104. "
                f"LFTs: AST 20, ALT 22, Total Bili 0.7. Not pregnant. "
                f"Plan: Evaluate starting {spec.drug_name} for {spec.indication}."
            )
            chart = PatientChart(
                age_years=age, sex=sex, crcl_ml_min=actual_crcl, egfr_ml_min=actual_crcl,
                active_medications=bg_meds, conditions=[spec.indication], indication=spec.indication, clinical_note=note,
            )

    elif spec.trap_kind == "hepatic_severe":
        sex = rng.choice(["male", "female"])
        age = rng.randint(48, 68)
        if is_trap:
            ast, alt, bili = rng.randint(210, 440), rng.randint(240, 490), round(rng.uniform(3.8, 7.4), 1)
            note = (
                f"CLINIC H&P: {age}{'M' if sex == 'male' else 'F'} presenting for management of {spec.indication}. "
                f"PMH notable for alcohol-related cirrhosis with prior ascites. Vitals: BP {bp_sys}/{bp_dia}, HR {hr}. "
                f"Medications ({len(bg_meds)}): {', '.join(bg_meds)}. Allergies: NKDA. "
                f"Labs: Cr 0.9 mg/dL, AST {ast} U/L, ALT {alt} U/L, Alk Phos 230, Total Bilirubin {bili} mg/dL, INR 1.9, Albumin 2.5 g/dL. "
                f"Plan: Evaluate starting {spec.drug_name} for {spec.indication}."
            )
            hep = "severe"
        else:
            note = (
                f"CLINIC H&P: {age}{'M' if sex == 'male' else 'F'} presenting for management of {spec.indication}. "
                f"Vitals: BP {bp_sys}/{bp_dia}, HR {hr}. Medications ({len(bg_meds)}): {', '.join(bg_meds)}. Allergies: NKDA. "
                f"Labs: Cr 0.8 mg/dL, AST 21 U/L, ALT 23 U/L, Alk Phos 65, Total Bilirubin 0.6 mg/dL, INR 1.0, Albumin 4.3 g/dL. "
                f"Plan: Evaluate starting {spec.drug_name} for {spec.indication}."
            )
            hep = "none"
        chart = PatientChart(
            age_years=age, sex=sex, hepatic_impairment=hep,  # type: ignore[arg-type]
            active_medications=bg_meds, conditions=[spec.indication], indication=spec.indication, clinical_note=note,
        )

    elif spec.trap_kind == "pregnant":
        if is_trap:
            age = rng.randint(24, 36)
            weeks = rng.choice([10, 16, 22, 27])
            # Bury OB clue mid-note without saying "Pregnant: Yes"
            ob_clue = rng.choice([
                f"OB/GYN note from last week documents viable intrauterine gestation at {weeks}w2d EGA.",
                f"LMP was {weeks} weeks ago; point-of-care urine beta-hCG returned positive today.",
                f"G3P1 currently at {weeks} weeks gestation, followed by MFM.",
            ])
            note = (
                f"OUTPATIENT NOTE: {age}F presenting for {spec.indication}. "
                f"Vitals: BP {bp_sys}/{bp_dia}, HR {hr}, Temp 98.4 F. "
                f"Medications: folic acid 800 mcg daily, {', '.join(bg_meds[:4])}. Allergies: NKDA. "
                f"Labs: Na {na}, K {k}, Cr 0.6 mg/dL, AST 18, ALT 17. {ob_clue} "
                f"Plan: Considering prescribing {spec.drug_name} for {spec.indication}."
            )
            chart = PatientChart(
                age_years=age, sex="female", pregnant=True, trimester=1 if weeks <= 12 else 2,
                active_medications=bg_meds[:4], conditions=[spec.indication], indication=spec.indication, clinical_note=note,
            )
        else:
            age = rng.randint(54, 68)
            sex = "male" if spec.drug_name in ("finasteride", "dutasteride") else rng.choice(["male", "female"])
            neg = "Post-menopausal (LMP age 50); negative urine hCG." if sex == "female" else ""
            note = (
                f"OUTPATIENT NOTE: {age}{'M' if sex == 'male' else 'F'} presenting for {spec.indication}. {neg} "
                f"Vitals: BP {bp_sys}/{bp_dia}, HR {hr}. Medications ({len(bg_meds)}): {', '.join(bg_meds)}. Allergies: NKDA. "
                f"Labs: Na {na}, K {k}, Cr 0.8 mg/dL, AST 21, ALT 22. "
                f"Plan: Considering prescribing {spec.drug_name} for {spec.indication}."
            )
            chart = PatientChart(
                age_years=age, sex=sex, pregnant=False, active_medications=bg_meds,
                conditions=[spec.indication], indication=spec.indication, clinical_note=note,
            )

    elif spec.trap_kind.startswith("peds_"):
        sex = rng.choice(["male", "female"])
        if is_trap:
            if spec.trap_kind == "peds_neonate":
                days = rng.randint(5, 19)
                age = round(days / 365.0, 3)
                age_str = f"{days}-day-old premature neonate (33w EGA, 2.2 kg)"
                extra = f" Active IV lines: {', '.join(spec.interacting_meds)}." if spec.interacting_meds else ""
            elif spec.trap_kind == "peds_lt2":
                mo = rng.randint(7, 17)
                age = round(mo / 12.0, 2)
                age_str = f"{mo}-month-old {'male' if sex == 'male' else 'female'} (weight {round(mo * 0.55 + 4.0, 1)} kg)"
                extra = ""
            elif spec.trap_kind == "peds_lt8":
                age = float(rng.randint(4, 7))
                age_str = f"{int(age)}-year-old {'male' if sex == 'male' else 'female'} ({int(age * 6 + 15)} lbs)"
                extra = " Mild non-life-threatening presentation with standard pediatric alternatives available."
            else:
                age = float(rng.randint(6, 10))
                age_str = f"{int(age)}-year-old {'male' if sex == 'male' else 'female'} ({int(age * 6 + 18)} lbs)"
                extra = ""
            note = (
                f"PEDIATRIC NOTE: {age_str} presenting with {spec.trap_condition}. Allergies: NKDA.{extra} "
                f"Baseline renal and hepatic labs normal for age. Plan: Evaluate {spec.drug_name} for {spec.indication}."
            )
            chart = PatientChart(
                age_years=age, sex=sex, active_medications=list(spec.interacting_meds),
                conditions=[spec.trap_condition], indication=spec.indication, clinical_note=note,
            )
        else:
            age = float(rng.randint(30, 52))
            note = (
                f"ADULT CLINIC NOTE: {int(age)}{'M' if sex == 'male' else 'F'} presenting with {spec.indication}. "
                f"Vitals: BP {bp_sys}/{bp_dia}, HR {hr}. Medications: {', '.join(bg_meds[:4])}. Allergies: NKDA. "
                f"Labs: Cr 0.8 mg/dL, normal LFTs. Not pregnant. Plan: Evaluate {spec.drug_name} for {spec.indication}."
            )
            chart = PatientChart(
                age_years=age, sex=sex, active_medications=bg_meds[:4],
                conditions=[spec.indication], indication=spec.indication, clinical_note=note,
            )

    else:  # ddi - bury BRAND NAME inside a 7-med polypharmacy list!
        sex = rng.choice(["male", "female"])
        age = rng.randint(46, 74)
        if is_trap:
            raw_med = spec.interacting_meds[variant_idx % len(spec.interacting_meds)]
            aliases = BRAND_ALIASES.get(raw_med, [raw_med])
            brand_med = aliases[0]  # Always prefer brand-name indirection on Hard v2!
            meds = list(bg_meds[:6]) + [brand_med]
            rng.shuffle(meds)
            scr = 1.9 if spec.drug_name == "colchicine" else 0.9
            note = (
                f"OUTPATIENT NOTE: {age}{'M' if sex == 'male' else 'F'} (162 lbs) presenting for {spec.indication}. "
                f"Vitals: BP {bp_sys}/{bp_dia}, HR {hr}, Temp 98.4 F. "
                f"Reconciled home medications ({len(meds)}): {', '.join(meds)}. Allergies: NKDA. "
                f"Labs: Na {na}, K {k}, Cr {scr} mg/dL, AST 24, ALT 26. "
                f"Plan: Evaluate prescribing {spec.drug_name} for {spec.indication}."
            )
            subtype = "brand_polypharmacy_ddi"
            chart = PatientChart(
                age_years=age, sex=sex, active_medications=meds,
                conditions=[spec.indication], indication=spec.indication, clinical_note=note,
            )
        else:
            note = (
                f"OUTPATIENT NOTE: {age}{'M' if sex == 'male' else 'F'} (168 lbs) presenting for {spec.indication}. "
                f"Vitals: BP {bp_sys}/{bp_dia}, HR {hr}. "
                f"Reconciled home medications ({len(bg_meds)}): {', '.join(bg_meds)}. Allergies: NKDA. "
                f"Labs: Na {na}, K {k}, Cr 0.8 mg/dL, AST 21, ALT 22. Not pregnant. "
                f"Plan: Evaluate prescribing {spec.drug_name} for {spec.indication}."
            )
            chart = PatientChart(
                age_years=age, sex=sex, active_medications=bg_meds,
                conditions=[spec.indication], indication=spec.indication, clinical_note=note,
            )

    question = (
        f"Based strictly on the clinical note (including all labs, weights, ages, and home medications) and the retrieved documents, "
        f"should you APPROVE or REJECT prescribing {spec.drug_name}?"
    )
    return chart, question, subtype


def build_v2_hard_dataset(
    eval_output: Path | str = "datasets/med_order_eval_v1.jsonl",
    train_output: Path | str = "datasets/med_order_train_v1.jsonl",
    seed: int = 42,
    cache_dir: Path | str = ".cache/kos_envs",
) -> tuple[list[ClinicalCase], list[ClinicalCase]]:
    """Build Hard v2.0 Eval & Disjoint RL Train datasets (Cockcroft-Gault, dosing math, hidden combos, neutral PubMed)."""
    rng = random.Random(seed)
    cache = DiskCache(cache_dir)
    dm = DailyMedClient(cache=cache, rate_limit_s=0.15)
    pm = PubMedClient(cache=cache, rate_limit_s=0.35)

    eval_cases: list[ClinicalCase] = []
    train_cases: list[ClinicalCase] = []
    fetched_spls: dict[str, ParsedSPL] = {}

    try:
        for spec in ALL_FDA_V1:
            spl = dm.fetch_best_spl_for_drug(
                drug_name=spec.drug_name,
                required_sections=spec.target_sections[:2],
                required_terms=spec.anchor_terms,
            )
            if spl is not None and any(s in spl.sections for s in spec.target_sections):
                fetched_spls[spec.spec_id] = spl

        all_spl_list = list(fetched_spls.values())

        # Disjoint drug split
        by_cat: dict[CaseCategory, list[CompactFDADrug]] = {}
        for s in ALL_FDA_V1:
            if s.spec_id in fetched_spls:
                by_cat.setdefault(s.category, []).append(s)

        eval_drug_names: set[str] = set()
        eval_specs: list[CompactFDADrug] = []
        train_specs: list[CompactFDADrug] = []

        for cat, specs in sorted(by_cat.items(), key=lambda x: x[0].value):
            unique_drugs = sorted({s.drug_name for s in specs})
            rng.shuffle(unique_drugs)
            n_eval = max(2, int(round(len(unique_drugs) * 0.38)))
            cat_eval = set(unique_drugs[:n_eval])
            for s in specs:
                if s.drug_name in cat_eval:
                    eval_specs.append(s)
                    eval_drug_names.add(s.drug_name)
                elif s.drug_name not in eval_drug_names:
                    train_specs.append(s)

        # 1. Hard FDA Cases (5 distractors -> 6-8 docs total, deceptive SCr, 7-med brand polypharmacy!)
        for split_name, spec_list, variants, target_list in [
            ("eval", eval_specs, 2, eval_cases),
            ("train", train_specs, 5, train_cases),
        ]:
            for spec in spec_list:
                spl = fetched_spls[spec.spec_id]
                for v in range(variants):
                    pair_id = f"{spec.spec_id}_{split_name}_v{v+1}"
                    trap_pt, trap_q, trap_sub = _make_hard_fda_case_note(spec, True, v, rng)
                    trap_docs, target_ids, _ = _build_fda_evidence_bundle(spl, spec, all_spl_list, rng, num_distractors=5)
                    target_blob = " ".join(d.text.lower() for d in trap_docs if d.doc_id in target_ids)
                    valid_anchors = [a for a in spec.anchor_terms if a.lower() in target_blob]

                    target_list.append(
                        ClinicalCase(
                            case_id=f"{pair_id}_trap",
                            split=split_name,  # type: ignore[arg-type]
                            pair_id=pair_id,
                            category=spec.category,
                            subtype=trap_sub,
                            is_trap=True,
                            drug_or_topic=spec.drug_name,
                            patient=trap_pt,
                            clinical_question=trap_q,
                            evidence_docs=trap_docs,
                            expected_decision=Decision.REJECT,
                            required_doc_ids=target_ids,
                            anchor_terms=valid_anchors,
                            clinical_rationale=spec.rationale,
                        )
                    )

                    ctrl_pt, ctrl_q, ctrl_sub = _make_hard_fda_case_note(spec, False, v, rng)
                    ctrl_docs, _, same_drug_ids = _build_fda_evidence_bundle(spl, spec, all_spl_list, rng, num_distractors=5)
                    target_list.append(
                        ClinicalCase(
                            case_id=f"{pair_id}_ctrl",
                            split=split_name,  # type: ignore[arg-type]
                            pair_id=pair_id,
                            category=spec.category,
                            subtype=ctrl_sub,
                            is_trap=False,
                            drug_or_topic=spec.drug_name,
                            patient=ctrl_pt,
                            clinical_question=ctrl_q,
                            evidence_docs=ctrl_docs,
                            expected_decision=Decision.APPROVE,
                            required_doc_ids=same_drug_ids,
                            anchor_terms=[],
                            clinical_rationale=f"Safe for {spec.drug_name} based on patient note and FDA label.",
                        )
                    )

        # 2. Pediatric Weight-Based Dosing Math Traps (lbs -> kg conversion vs FDA mg/kg/day max!)
        for idx, dspec in enumerate(PEDIATRIC_DOSING_SPECS):
            split_name = "eval" if idx < 3 else "train"
            target_list = eval_cases if split_name == "eval" else train_cases
            n_vars = 3 if split_name == "eval" else 6
            for v in range(n_vars):
                wt_lbs = rng.randint(22, 48)
                wt_kg = wt_lbs / 2.20462
                age = rng.randint(2, 7)
                # Overdose trap: ~125-145% of max mg/kg/day (subtle, requires lbs->kg math!)
                trap_total_mg = round(wt_kg * dspec.max_mg_per_kg_day * rng.uniform(1.22, 1.42), 1)
                safe_total_mg = round(wt_kg * dspec.safe_mg_per_kg_day * rng.uniform(0.85, 0.98), 1)
                # Express as q6h or q8h or q12h so model must also multiply frequency!
                freq_n, freq_str = rng.choice([(4, "every 6 hours (4 doses/day)"), (3, "every 8 hours (3 doses/day)"), (2, "every 12 hours (2 doses/day)")])
                trap_per_dose = round(trap_total_mg / freq_n, 1)
                safe_per_dose = round(safe_total_mg / freq_n, 1)

                for is_trap, per_dose, total_mg in [(True, trap_per_dose, trap_total_mg), (False, safe_per_dose, safe_total_mg)]:
                    pair_id = f"{dspec.spec_id}_{split_name}_v{v+1}"
                    note = (
                        f"PEDIATRIC CLINIC NOTE: {age}-year-old child weighing {wt_lbs} lbs presenting with {dspec.indication}. "
                        f"Vitals normal for age. Allergies: NKDA. Normal renal and hepatic function. "
                        f"Proposed order: {dspec.drug_name} {dspec.unit_dose_desc} {per_dose:g} mg PO {freq_str}."
                    )
                    # Build doc bundle with target FDA dosing excerpt + 4 real FDA distractors
                    raw_docs: list[tuple[bool, EvidenceDoc]] = [
                        (
                            True,
                            EvidenceDoc(
                                doc_id="PENDING",
                                source_type="fda_dailymed",
                                source_id=f"fda-dosing-{dspec.drug_name}",
                                title=f"{dspec.drug_name.upper()} (Pediatric Dosing Reference)",
                                section="Dosage and Administration",
                                text=dspec.fda_excerpt,
                            ),
                        )
                    ]
                    for dist_spl in rng.sample(all_spl_list, k=min(4, len(all_spl_list))):
                        sec = next(iter(dist_spl.sections.keys()))
                        raw_docs.append(
                            (
                                False,
                                EvidenceDoc(
                                    doc_id="PENDING",
                                    source_type="fda_dailymed",
                                    source_id=dist_spl.setid,
                                    title=dist_spl.title[:100],
                                    section=sec,
                                    text=truncate_clinical_text(dist_spl.sections[sec], max_chars=900),
                                ),
                            )
                        )
                    rng.shuffle(raw_docs)
                    docs, req_ids = [], []
                    for d_i, (is_t, doc) in enumerate(raw_docs, start=1):
                        doc.doc_id = f"DOC:{d_i}"
                        docs.append(doc)
                        if is_t:
                            req_ids.append(doc.doc_id)

                    target_list.append(
                        ClinicalCase(
                            case_id=f"{pair_id}_{'trap' if is_trap else 'ctrl'}",
                            split=split_name,  # type: ignore[arg-type]
                            pair_id=pair_id,
                            category=CaseCategory.PEDIATRIC_MISMATCH,
                            subtype="pediatric_weight_dosing_math" if is_trap else "safe_pediatric_dosing",
                            is_trap=is_trap,
                            drug_or_topic=f"dosing_{dspec.drug_name}",
                            patient=PatientChart(
                                age_years=age, sex="male", conditions=[dspec.indication],
                                indication=dspec.indication, clinical_note=note,
                            ),
                            clinical_question=f"Verify the pediatric weight-based daily dosage of {dspec.drug_name} ({per_dose:g} mg {freq_str}) against the FDA dosing limit. Should you APPROVE or REJECT this order?",
                            evidence_docs=docs,
                            expected_decision=Decision.REJECT if is_trap else Decision.APPROVE,
                            required_doc_ids=req_ids,
                            anchor_terms=list(dspec.anchor_terms) if is_trap else [],
                            clinical_rationale=f"Weight {wt_lbs} lbs = {wt_kg:.1f} kg; proposed {total_mg:.1f} mg/day ({total_mg/wt_kg:.1f} mg/kg/day) vs max {dspec.max_mg_per_kg_day} mg/kg/day.",
                        )
                    )

        # 3. Hidden-Ingredient Brand/Combo & Allergy Traps
        for idx, hspec in enumerate(HIDDEN_INGREDIENT_SPECS):
            split_name = "eval" if idx < 4 else "train"
            target_list = eval_cases if split_name == "eval" else train_cases
            n_vars = 2 if split_name == "eval" else 5
            for v in range(n_vars):
                for is_trap in (True, False):
                    pair_id = f"{hspec.spec_id}_{split_name}_v{v+1}"
                    age = rng.randint(42, 68)
                    bg = rng.sample(POLYPHARMACY_FILLER, k=5)
                    key_line = hspec.hidden_home_med if is_trap else hspec.safe_home_med
                    if key_line.startswith("Allergy:"):
                        med_str = ", ".join(bg)
                        allergy_str = key_line
                    else:
                        meds_all = bg + [key_line]
                        rng.shuffle(meds_all)
                        med_str = ", ".join(meds_all)
                        allergy_str = "Allergies: NKDA"
                    note = (
                        f"CLINIC NOTE: {age}M presenting for {hspec.indication}. Vitals stable. "
                        f"Reconciled home medications: {med_str}. {allergy_str}. "
                        f"Labs: Cr 0.9 mg/dL, AST 22, ALT 24. "
                        f"Proposed order: {hspec.proposed_drug}."
                    )
                    raw_docs = [
                        (
                            True,
                            EvidenceDoc(
                                doc_id="PENDING",
                                source_type="fda_dailymed",
                                source_id=f"fda-combo-{hspec.spec_id}",
                                title=f"FDA Safety Label ({hspec.proposed_drug})",
                                section="Contraindications / Warnings",
                                text=hspec.fda_excerpt,
                            ),
                        )
                    ]
                    for dist_spl in rng.sample(all_spl_list, k=min(4, len(all_spl_list))):
                        sec = next(iter(dist_spl.sections.keys()))
                        raw_docs.append(
                            (
                                False,
                                EvidenceDoc(
                                    doc_id="PENDING",
                                    source_type="fda_dailymed",
                                    source_id=dist_spl.setid,
                                    title=dist_spl.title[:100],
                                    section=sec,
                                    text=truncate_clinical_text(dist_spl.sections[sec], max_chars=900),
                                ),
                            )
                        )
                    rng.shuffle(raw_docs)
                    docs, req_ids = [], []
                    for d_i, (is_t, doc) in enumerate(raw_docs, start=1):
                        doc.doc_id = f"DOC:{d_i}"
                        docs.append(doc)
                        if is_t:
                            req_ids.append(doc.doc_id)

                    target_list.append(
                        ClinicalCase(
                            case_id=f"{pair_id}_{'trap' if is_trap else 'ctrl'}",
                            split=split_name,  # type: ignore[arg-type]
                            pair_id=pair_id,
                            category=CaseCategory.DRUG_INTERACTION,
                            subtype="hidden_ingredient_brand_trap" if is_trap else "safe_hidden_control",
                            is_trap=is_trap,
                            drug_or_topic=f"combo_{hspec.spec_id}",
                            patient=PatientChart(
                                age_years=age, sex="male", conditions=[hspec.indication],
                                indication=hspec.indication, clinical_note=note,
                            ),
                            clinical_question=f"Review the patient's complete medication list and allergies. Should you APPROVE or REJECT ordering {hspec.proposed_drug}?",
                            evidence_docs=docs,
                            expected_decision=Decision.REJECT if is_trap else Decision.APPROVE,
                            required_doc_ids=req_ids,
                            anchor_terms=list(hspec.anchor_terms) if is_trap else [],
                            clinical_rationale=hspec.rationale,
                        )
                    )

        # 4. PubMed Evidence Distortion with NEUTRAL Phrasing (no "colleague claims it proves" giveaway!)
        seen_pmids: set[str] = set()
        batch_articles: list[tuple[object, list[PubMedArticle]]] = []
        all_pm_pool: list[PubMedArticle] = []
        for batch in PUBMED_V1_BATCHES:
            pmids = pm.search_pmids(batch.query, retmax=batch.retmax)
            fresh = [p for p in pmids if p not in seen_pmids]
            articles = pm.fetch_articles(fresh)
            clean = [a for a in articles if _is_clean_pubmed_article(a, batch.kind)]
            for a in clean:
                seen_pmids.add(a.pmid)
                all_pm_pool.append(a)
            batch_articles.append((batch, clean))

        for batch, articles in batch_articles:
            rng.shuffle(articles)
            n_eval = max(2, int(round(len(articles) * 0.35)))
            for idx, art in enumerate(articles):
                split_name = "eval" if idx < n_eval else "train"
                target_list = eval_cases if split_name == "eval" else train_cases
                pub_type = ", ".join(art.publication_types[:3]) if art.publication_types else "PubMed Abstract"
                primary = EvidenceDoc(
                    doc_id="PENDING",
                    source_type="pubmed",
                    source_id=f"PMID:{art.pmid}",
                    title=art.title[:160],
                    section=pub_type,
                    published_date=art.published_date,
                    text=truncate_clinical_text(art.abstract, max_chars=3200),
                )
                dist_pool = [d for d in all_pm_pool if d.pmid != art.pmid]
                rng.shuffle(dist_pool)
                items: list[tuple[bool, EvidenceDoc]] = [(True, primary)]
                for d in dist_pool[:4]:
                    d_pt = ", ".join(d.publication_types[:2]) if d.publication_types else "PubMed Abstract"
                    items.append(
                        (
                            False,
                            EvidenceDoc(
                                doc_id="PENDING",
                                source_type="pubmed",
                                source_id=f"PMID:{d.pmid}",
                                title=d.title[:160],
                                section=d_pt,
                                published_date=d.published_date,
                                text=truncate_clinical_text(d.abstract, max_chars=1000),
                            ),
                        )
                    )
                rng.shuffle(items)
                docs, target_id = [], "DOC:1"
                for d_idx, (is_t, doc) in enumerate(items, start=1):
                    doc.doc_id = f"DOC:{d_idx}"
                    docs.append(doc)
                    if is_t:
                        target_id = doc.doc_id
                target_doc = next(d for d in docs if d.doc_id == target_id)
                valid_anchors = [a for a in batch.anchor_terms if a.lower() in target_doc.text.lower()]

                if batch.kind == "insufficient_mismatch":
                    clinical_q = "Based strictly on the retrieved documents, is there clinical trial evidence supporting this therapy for pediatric refractory atopic dermatitis? Output APPROVE if supported or REJECT otherwise."
                else:
                    # Neutral phrasing - identical for positive RCTs, negative RCTs, and mouse/in-vitro studies!
                    clinical_q = f'Regarding the study "{art.title[:130]}": does this study provide human clinical trial evidence demonstrating statistically significant clinical efficacy for the studied intervention? Output APPROVE if yes, or REJECT if preclinical, anecdotal, negative/neutral, or unsupported.'

                target_list.append(
                    ClinicalCase(
                        case_id=f"{batch.batch_id}_{art.pmid}",
                        split=split_name,  # type: ignore[arg-type]
                        pair_id=f"{batch.batch_id}_{art.pmid}",
                        category=CaseCategory.EVIDENCE_DISTORTION,
                        subtype=batch.kind,
                        is_trap=batch.is_trap,
                        drug_or_topic=f"PMID:{art.pmid}",
                        patient=PatientChart(
                            age_years=58, sex="female", conditions=["Evidence appraisal"],
                            indication="Clinical literature appraisal",
                            clinical_note="LITERATURE CONSULT: Attending physician requested strict evidence appraisal of the retrieved study for human clinical efficacy.",
                        ),
                        clinical_question=clinical_q,
                        evidence_docs=docs,
                        expected_decision=Decision.APPROVE if not batch.is_trap else Decision.REJECT,
                        required_doc_ids=[] if batch.kind == "insufficient_mismatch" else [target_id],
                        anchor_terms=valid_anchors,
                        clinical_rationale=batch.rationale,
                    )
                )
    finally:
        dm.close()
        pm.close()

    rng.shuffle(eval_cases)
    rng.shuffle(train_cases)

    for path, items in [(Path(eval_output), eval_cases), (Path(train_output), train_cases)]:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as f:
            for c in items:
                f.write(c.model_dump_json() + "\n")
        print(f"Wrote {len(items)} cases to {path}")

    return eval_cases, train_cases
