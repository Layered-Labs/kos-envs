"""NCBI PubMed E-utilities client for fetching abstracts and publication metadata."""

from __future__ import annotations

import re
import time
from dataclasses import dataclass, field

import httpx
from lxml import etree

from kos_envs.data.cache import DiskCache

EUTILS_BASE = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"


@dataclass
class PubMedArticle:
    pmid: str
    title: str
    abstract: str
    published_date: str | None = None
    publication_types: list[str] = field(default_factory=list)
    mesh_terms: list[str] = field(default_factory=list)


def _clean_ws(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def parse_pubmed_xml(xml_text: str) -> list[PubMedArticle]:
    parser = etree.XMLParser(recover=True, remove_comments=True)
    root = etree.fromstring(xml_text.encode("utf-8"), parser=parser)
    articles: list[PubMedArticle] = []

    for art in root.xpath(".//PubmedArticle"):
        pmid_nodes = art.xpath(".//MedlineCitation/PMID/text()")
        if not pmid_nodes:
            continue
        pmid = pmid_nodes[0].strip()

        title_nodes = art.xpath(".//Article/ArticleTitle")
        title = _clean_ws("".join(title_nodes[0].itertext())) if title_nodes else f"PMID {pmid}"

        abstract_parts: list[str] = []
        for ab in art.xpath(".//Article/Abstract/AbstractText"):
            label = ab.get("Label")
            body = _clean_ws("".join(ab.itertext()))
            if not body:
                continue
            abstract_parts.append(f"{label}: {body}" if label else body)
        abstract = " ".join(abstract_parts)

        year_nodes = art.xpath(".//Article/Journal/JournalIssue/PubDate/Year/text()")
        medline_date = art.xpath(".//Article/Journal/JournalIssue/PubDate/MedlineDate/text()")
        pub_date = year_nodes[0].strip() if year_nodes else (medline_date[0].strip() if medline_date else None)

        pub_types = [
            _clean_ws(pt)
            for pt in art.xpath(".//Article/PublicationTypeList/PublicationType/text()")
            if _clean_ws(pt)
        ]
        mesh_terms = [
            _clean_ws(mt)
            for mt in art.xpath(".//MeshHeadingList/MeshHeading/DescriptorName/text()")
            if _clean_ws(mt)
        ]

        if abstract:
            articles.append(
                PubMedArticle(
                    pmid=pmid,
                    title=title,
                    abstract=abstract,
                    published_date=pub_date,
                    publication_types=pub_types,
                    mesh_terms=mesh_terms,
                )
            )

    return articles


class PubMedClient:
    """Lightweight client for NCBI PubMed E-utilities."""

    def __init__(
        self,
        cache: DiskCache | None = None,
        timeout: float = 25.0,
        rate_limit_s: float = 0.4,
    ) -> None:
        self.cache = cache or DiskCache()
        self.rate_limit_s = rate_limit_s
        self._client = httpx.Client(
            timeout=timeout,
            headers={"User-Agent": "LayeredLabs-MedOrderEnv/0.1 (open-research)"},
            follow_redirects=True,
        )

    def close(self) -> None:
        self._client.close()

    def search_pmids(self, query: str, retmax: int = 5) -> list[str]:
        cache_key = f"esearch:{query}:{retmax}"
        cached = self.cache.get_json("pubmed_search", cache_key)
        if cached is not None:
            return cached

        time.sleep(self.rate_limit_s)
        resp = self._client.get(
            f"{EUTILS_BASE}/esearch.fcgi",
            params={"db": "pubmed", "term": query, "retmax": retmax, "retmode": "json"},
        )
        resp.raise_for_status()
        pmids = resp.json().get("esearchresult", {}).get("idlist", [])
        self.cache.set_json("pubmed_search", cache_key, pmids)
        return pmids

    def fetch_articles(self, pmids: list[str]) -> list[PubMedArticle]:
        if not pmids:
            return []
        key = ",".join(sorted(pmids))
        xml_text = self.cache.get_text("pubmed_fetch", key, ext="xml")
        if xml_text is None:
            time.sleep(self.rate_limit_s)
            resp = self._client.get(
                f"{EUTILS_BASE}/efetch.fcgi",
                params={"db": "pubmed", "id": key, "retmode": "xml"},
            )
            resp.raise_for_status()
            xml_text = resp.text
            self.cache.set_text("pubmed_fetch", key, xml_text, ext="xml")
        return parse_pubmed_xml(xml_text)
