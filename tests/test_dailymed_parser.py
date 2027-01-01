"""Tests for HL7 SPL XML LOINC section parsing."""

from kos_envs.data.dailymed import parse_spl_xml

SAMPLE_SPL = """<?xml version="1.0" encoding="UTF-8"?>
<document xmlns="urn:hl7-org:v3">
  <title>METFORMIN HYDROCHLORIDE tablet</title>
  <component>
    <structuredBody>
      <component>
        <section>
          <code code="34070-3" codeSystem="2.16.840.1.113883.6.1" displayName="CONTRAINDICATIONS SECTION"/>
          <title>4 CONTRAINDICATIONS</title>
          <text>
            <paragraph>Metformin is contraindicated in patients with severe renal impairment (eGFR below 30 mL/min/1.73 m2).</paragraph>
          </text>
        </section>
      </component>
      <component>
        <section>
          <code code="34067-9" codeSystem="2.16.840.1.113883.6.1" displayName="INDICATIONS SECTION"/>
          <title>1 INDICATIONS AND USAGE</title>
          <text>
            <paragraph>Indicated as an adjunct to diet and exercise to improve glycemic control in adults with type 2 diabetes mellitus.</paragraph>
          </text>
        </section>
      </component>
    </structuredBody>
  </component>
</document>
"""


def test_parse_spl_extracts_loinc_sections() -> None:
    parsed = parse_spl_xml(SAMPLE_SPL, setid="test-setid-123")
    assert parsed.setid == "test-setid-123"
    assert "METFORMIN" in parsed.title
    assert "Contraindications" in parsed.sections
    assert "Indications and Usage" in parsed.sections
    assert "eGFR below 30" in parsed.sections["Contraindications"]
