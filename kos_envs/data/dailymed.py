"""FDA DailyMed REST API client and HL7 SPL XML LOINC section parser."""

from __future__ import annotations

import re
import time
from dataclasses import dataclass, field
from typing import Iterable

import httpx
from lxml import etree

from kos_envs.data.cache import DiskCache

DAILYMED_BASE = "https://dailymed.nlm.nih.gov/dailymed/services/v2"

# Standard FDA SPL LOINC section codes
FDA_LOINC_SECTIONS: dict[str, str] = {
    "34066-1": "Boxed Warning",
    "34067-9": "Indications and Usage",
    "34068-7": "Dosage and Administration",
    "34070-3": "Contraindications",
    "43685-7": "Warnings and Precautions",
    "34073-7": "Drug Interactions",
    "43684-0": "Use in Specific Populations",
    "42228-7": "Pregnancy",
    "77290-5": "Lactation",
    "34081-0": "Pediatric Use",
    "34082-8": "Geriatric Use",
    "88828-9": "Renal Impairment",
    "88829-7": "Hepatic Impairment",
}


@dataclass
class ParsedSPL:
    setid: str
    title: str
    published_date: str | None = None
    sections: dict[str, str] = field(default_factory=dict)  # section_name -> clean text


def _clean_whitespace(text: str) -> str:
    text = re.sub(r"\s+", " ", text).strip()
    return text


def truncate_clinical_text(text: str, max_chars: int = 2200) -> str:
    """Truncate text cleanly at a sentence boundary."""
    text = _clean_whitespace(text)
    if len(text) <= max_chars:
        return text
    cut = text[:max_chars]
    last_period = cut.rfind(". ")
    if last_period > max_chars // 2:
        return cut[: last_period + 1]
    return cut.rstrip() + "..."


def parse_spl_xml(xml_text: str, setid: str, fallback_title: str = "", published_date: str | None = None) -> ParsedSPL:
    """Parse HL7 SPL XML and extract LOINC-coded clinical sections."""
    parser = etree.XMLParser(recover=True, remove_comments=True)
    root = etree.fromstring(xml_text.encode("utf-8"), parser=parser)

    title_nodes = root.xpath("/*[local-name()='document']/*[local-name()='title']")
    title = _clean_whitespace("".join(title_nodes[0].itertext())) if title_nodes else fallback_title
    if "these highlights do not include" in title.lower():
        title = re.split(r"highlights of prescribing information|these highlights do not include", title, flags=re.IGNORECASE)[0].strip(" -.")
    if not title:
        title = fallback_title or f"FDA SPL {setid}"

    sections: dict[str, str] = {}
    all_sections = root.xpath(".//*[local-name()='section']")
    for sec in all_sections:
        code_nodes = sec.xpath("./*[local-name()='code']/@code")
        if not code_nodes:
            continue
        code = code_nodes[0].strip()
        if code not in FDA_LOINC_SECTIONS:
            continue
        sec_name = FDA_LOINC_SECTIONS[code]
        # Gather direct text + nested text inside this section
        raw_text = _clean_whitespace(" ".join(sec.itertext()))
        if not raw_text:
            continue
        # Keep the longest/richest version if duplicate code appears
        if sec_name not in sections or len(raw_text) > len(sections[sec_name]):
            sections[sec_name] = raw_text

    return ParsedSPL(
        setid=setid,
        title=title,
        published_date=published_date,
        sections=sections,
    )


class DailyMedClient:
    """Lightweight client for FDA DailyMed public REST API."""

    def __init__(
        self,
        cache: DiskCache | None = None,
        timeout: float = 25.0,
        rate_limit_s: float = 0.25,
    ) -> None:
        self.cache = cache or DiskCache()
        self.timeout = timeout
        self.rate_limit_s = rate_limit_s
        self._client = httpx.Client(
            timeout=timeout,
            headers={"User-Agent": "LayeredLabs-MedOrderEnv/0.1 (open-research)"},
            follow_redirects=True,
        )

    def close(self) -> None:
        self._client.close()

    def search_drug(self, drug_name: str, pagesize: int = 8) -> list[dict]:
        cache_key = f"search:{drug_name.lower()}:{pagesize}"
        cached = self.cache.get_json("dailymed_search", cache_key)
        if cached is not None:
            return cached

        time.sleep(self.rate_limit_s)
        resp = self._client.get(
            f"{DAILYMED_BASE}/spls.json",
            params={"drug_name": drug_name, "pagesize": pagesize},
        )
        resp.raise_for_status()
        data = resp.json().get("data", [])
        self.cache.set_json("dailymed_search", cache_key, data)
        return data

    def fetch_spl(self, setid: str, title: str = "", published_date: str | None = None) -> ParsedSPL:
        xml_text = self.cache.get_text("dailymed_spl", setid, ext="xml")
        if xml_text is None:
            time.sleep(self.rate_limit_s)
            resp = self._client.get(f"{DAILYMED_BASE}/spls/{setid}.xml")
            resp.raise_for_status()
            xml_text = resp.text
            self.cache.set_text("dailymed_spl", setid, xml_text, ext="xml")
        return parse_spl_xml(xml_text, setid=setid, fallback_title=title, published_date=published_date)

    def fetch_best_spl_for_drug(
        self,
        drug_name: str,
        required_sections: Iterable[str] = ("Contraindications",),
        required_terms: Iterable[str] = (),
        max_candidates: int = 6,
    ) -> ParsedSPL | None:
        """Find the cleanest FDA label for a drug containing the required sections & anchor terms."""
        candidates = self.search_drug(drug_name, pagesize=max_candidates)
        req_secs = list(required_sections)
        req_terms_lower = [t.lower() for t in required_terms]

        best_spl: ParsedSPL | None = None
        best_score = -1

        for item in candidates[:max_candidates]:
            setid = item.get("setid")
            if not setid:
                continue
            title = item.get("title", drug_name)
            pub_date = item.get("published_date")
            try:
                spl = self.fetch_spl(setid=setid, title=title, published_date=pub_date)
            except Exception:
                continue

            score = 0
            # Prefer single-ingredient labels when searching a single drug
            is_combo = (" AND " in title.upper() or "/" in title) and " and " not in drug_name.lower()
            if is_combo:
                score -= 10
            if drug_name.lower() in title.lower():
                score += 3

            for sec in req_secs:
                if sec in spl.sections and len(spl.sections[sec]) > 60:
                    score += 5

            combined_text = " ".join(spl.sections.get(s, "") for s in req_secs).lower()
            if not combined_text:
                combined_text = " ".join(spl.sections.values()).lower()

            matched_terms = sum(1 for t in req_terms_lower if t in combined_text)
            score += matched_terms * 4

            if score > best_score:
                best_score = score
                best_spl = spl

            # Early stop if we found an ideal match
            if all(s in spl.sections for s in req_secs) and (
                not req_terms_lower or matched_terms > 0
            ) and " AND " not in title.upper():
                return spl

        return best_spl
