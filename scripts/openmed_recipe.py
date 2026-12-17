"""Recipe: Presidio + OpenMed transformer NER (replace spaCy NER).

Author: Vamsi
Pinned: presidio-analyzer 2.2.366, transformers 5.27.1, torch 2.16.0+cpu,
spacy 3.8.21 / en_core_web_lg 3.8.0,
model OpenMed/OpenMed-PII-SuperClinical-Large-434M-v1 (rev df7af99).

Install:
    pip install presidio-analyzer transformers torch
    python -m spacy download en_core_web_lg

Key step beyond notebook 5: merge adjacent same-type spans. OpenMed
emits first/last name and street/city/state/postcode separately; most
gold schemas annotate one PERSON / one LOCATION span, so unmerged
fragments fail span-IoU scoring and double-count in anonymization.
"""
from __future__ import annotations

import re

from presidio_analyzer import AnalyzerEngine, RecognizerRegistry
from presidio_analyzer.nlp_engine import NlpEngineProvider
from presidio_analyzer.predefined_recognizers.ner import HuggingFaceNerRecognizer

LABEL_MAPPING = {
    "first_name": "PERSON", "last_name": "PERSON",
    "city": "LOCATION", "state": "LOCATION", "country": "LOCATION",
    "county": "LOCATION", "street_address": "LOCATION",
    "postcode": "ZIP_CODE", "company_name": "ORGANIZATION",
    "age": "AGE", "date": "DATE_TIME", "date_time": "DATE_TIME",
    "time": "DATE_TIME", "date_of_birth": "DATE_TIME",
    "email": "EMAIL_ADDRESS", "phone_number": "PHONE_NUMBER",
    "fax_number": "PHONE_NUMBER", "url": "URL",
    "credit_debit_card": "CREDIT_CARD", "ssn": "US_SSN",
    "bank_routing_number": "US_BANK_NUMBER",
    "certificate_license_number": "US_DRIVER_LICENSE",
    "ipv4": "IP_ADDRESS", "ipv6": "IP_ADDRESS",
    # Remaining OpenMed labels (occupation, account_number, user_name,
    # password, ids, demographics, ...) map to their own entity types;
    # see run_openmed.py LABEL_MAPPING for the full table.
}


def build_analyzer(hybrid: bool = False) -> AnalyzerEngine:
    nlp_engine = NlpEngineProvider(
        nlp_configuration={
            "nlp_engine_name": "spacy",
            "models": [{"lang_code": "en", "model_name": "en_core_web_lg"}],
        }
    ).create_engine()
    registry = RecognizerRegistry()
    registry.load_predefined_recognizers(nlp_engine=nlp_engine)
    if not hybrid:
        registry.remove_recognizer("SpacyRecognizer")
    registry.add_recognizer(
        HuggingFaceNerRecognizer(
            model_name="OpenMed/OpenMed-PII-SuperClinical-Large-434M-v1",
            label_mapping=LABEL_MAPPING,
            aggregation_strategy="first",
            threshold=0.3,
        )
    )
    return AnalyzerEngine(
        nlp_engine=nlp_engine, registry=registry, supported_languages=["en"]
    )


def merge_adjacent(results, text: str):
    """Merge adjacent same-type spans separated by <=1 space/punct char."""
    merged = []
    for r in sorted(results, key=lambda x: (x.start, x.end)):
        if (
            merged
            and merged[-1].entity_type == r.entity_type
            and r.start - merged[-1].end <= 1
            and re.fullmatch(r"[\s,.\-]*", text[merged[-1].end:r.start])
        ):
            m = merged[-1]
            m.end = max(m.end, r.end)
            m.score = max(m.score, r.score)
        else:
            merged.append(r)
    return merged


if __name__ == "__main__":
    analyzer = build_analyzer()
    text = "John Smith lives in Seattle, email john@example.com"
    for r in merge_adjacent(analyzer.analyze(text=text, language="en"), text):
        print(r.entity_type, text[r.start:r.end], round(r.score, 3))
