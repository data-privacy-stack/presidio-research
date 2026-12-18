"""Recipe: Presidio + OpenMed transformer NER (replace spaCy NER).

Pinned versions used for the evaluation in
docs/openmed_recipe_evaluation.md: presidio-analyzer 2.2.366,
transformers 5.27.1, torch 2.16.0+cpu, spacy 3.8.21 /
en_core_web_lg 3.8.0, model
OpenMed/OpenMed-PII-SuperClinical-Large-434M-v1 (rev df7af99).
The smaller OpenMed/OpenMed-PII-BioClinicalModern-Base-149M-v1
(rev 732b1c5) uses the same label set and mapping.

Install:
    pip install presidio-analyzer transformers torch
    python -m spacy download en_core_web_lg

Key step beyond notebook 5: merge adjacent same-type spans. OpenMed
emits first/last name and street/city/state separately; most gold
schemas annotate one PERSON / one LOCATION span, so unmerged
fragments fail span-IoU scoring and double-count in anonymization.
Merging is a span-granularity fix, not extra detection: token- and
character-level binary scores are unchanged by it (see the
ablation in the evaluation doc).
"""

from __future__ import annotations

import copy

from presidio_analyzer import AnalyzerEngine, RecognizerRegistry
from presidio_analyzer.nlp_engine import NlpEngineProvider
from presidio_analyzer.predefined_recognizers.ner import HuggingFaceNerRecognizer

MODEL_434M = "OpenMed/OpenMed-PII-SuperClinical-Large-434M-v1"
MODEL_149M = "OpenMed/OpenMed-PII-BioClinicalModern-Base-149M-v1"

# Full OpenMed label mapping. Notebook 5's mapping projected onto
# Presidio entity types: first/last name -> PERSON;
# city/state/country/county/street -> LOCATION. Finer labels are
# kept where a Presidio type exists so excluded-type counts stay
# visible during scoring.
LABEL_MAPPING = {
    "first_name": "PERSON",
    "last_name": "PERSON",
    "age": "AGE",
    "gender": "GENDER",
    "date_of_birth": "DATE_TIME",
    "blood_type": "BLOOD_TYPE",
    "occupation": "OCCUPATION",
    "education_level": "EDUCATION_LEVEL",
    "employment_status": "EMPLOYMENT_STATUS",
    "language": "LANGUAGE",
    "race_ethnicity": "ETHNICITY",
    "sexuality": "SEXUALITY",
    "political_view": "POLITICAL_VIEW",
    "religious_belief": "RELIGIOUS_BELIEF",
    "biometric_identifier": "BIOMETRIC_IDENTIFIER",
    "pin": "ID",
    "account_number": "ACCOUNT_NUMBER",
    "customer_id": "ID",
    "employee_id": "ID",
    "unique_id": "ID",
    "bank_routing_number": "US_BANK_NUMBER",
    "swift_bic": "SWIFT_CODE",
    "certificate_license_number": "US_DRIVER_LICENSE",
    "medical_record_number": "MEDICAL_LICENSE",
    "health_plan_beneficiary_number": "ID",
    "credit_debit_card": "CREDIT_CARD",
    "cvv": "CVV",
    "ssn": "US_SSN",
    "tax_id": "ID",
    "license_plate": "LICENSE_PLATE",
    "vehicle_identifier": "ID",
    "mac_address": "ID",
    "device_identifier": "ID",
    "password": "PASSWORD",
    "user_name": "USER_NAME",
    "email": "EMAIL_ADDRESS",
    "phone_number": "PHONE_NUMBER",
    "fax_number": "PHONE_NUMBER",
    "url": "URL",
    "city": "LOCATION",
    "country": "LOCATION",
    "county": "LOCATION",
    "state": "LOCATION",
    "street_address": "LOCATION",
    "coordinate": "COORDINATE",
    "postcode": "ZIP_CODE",
    "ipv4": "IP_ADDRESS",
    "ipv6": "IP_ADDRESS",
    "date": "DATE_TIME",
    "date_time": "DATE_TIME",
    "time": "DATE_TIME",
    "company_name": "ORGANIZATION",
}


def build_analyzer(hybrid: bool = False, model_name: str = MODEL_434M):
    """Build the recipe analyzer.

    hybrid=False replaces SpacyRecognizer with the OpenMed
    recognizer; hybrid=True keeps both NERs (spaCy still supplies
    NRP and DATE_TIME spans OpenMed misses).
    """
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
            model_name=model_name,
            label_mapping=LABEL_MAPPING,
            aggregation_strategy="first",
            threshold=0.3,
        )
    )
    return AnalyzerEngine(
        nlp_engine=nlp_engine, registry=registry, supported_languages=["en"]
    )


# Gaps that may separate fragments of one entity: nothing (HF spans
# often include the separating space), a space, a comma, or a
# period. A hyphen is deliberately excluded ("Paris-London" is two
# locations), and a newline only joins LOCATION fragments (street /
# city / state lines of one address), never names on consecutive
# lines.
_MERGE_GAPS = {"", " ", ",", "."}
_NEWLINE_MERGE_TYPES = {"LOCATION"}


def _mergeable(prev, result, text: str) -> bool:
    if prev.entity_type != result.entity_type:
        return False
    gap = text[prev.end : result.start]
    if gap in _MERGE_GAPS:
        return True
    return gap == "\n" and result.entity_type in _NEWLINE_MERGE_TYPES


def merge_adjacent(results, text: str):
    """Merge adjacent same-type spans separated by a fragment gap.

    Returns new result objects; the input results are not mutated.
    The merged score is the max of the fragment scores.
    """
    merged = []
    for result in sorted(results, key=lambda r: (r.start, r.end)):
        if merged and _mergeable(merged[-1], result, text):
            prev = merged[-1]
            combined = copy.copy(prev)
            combined.end = max(prev.end, result.end)
            combined.score = max(prev.score, result.score)
            merged[-1] = combined
        else:
            merged.append(copy.copy(result))
    return merged


if __name__ == "__main__":
    analyzer = build_analyzer()
    text = "John Smith lives in Seattle, email john@example.com"
    for r in merge_adjacent(analyzer.analyze(text=text, language="en"), text):
        print(r.entity_type, text[r.start : r.end], round(r.score, 3))
