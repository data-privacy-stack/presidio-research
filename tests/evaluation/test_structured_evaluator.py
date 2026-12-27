"""Tests for StructuredEvaluator and the structured adapter (ADR-004)."""

from types import SimpleNamespace

import pandas as pd
import pytest

from presidio_evaluator.entity_mapping import CanonicalMapper
from presidio_evaluator.evaluation import (
    StructuredEvaluator,
    structured_analysis_to_results_df,
)

# ADR-004 worked example: 8-column table. phone is a binary TP but a type
# error, ssn is a miss, age is a false positive.
WORKED_GROUND_TRUTH = {
    "name": "PERSON",
    "email": "EMAIL_ADDRESS",
    "phone": "PHONE_NUMBER",
    "ssn": "US_SSN",
    "age": "NON_PII",
    "order_id": "NON_PII",
    "price": "NON_PII",
    "internal_code": "NON_PII",
}
WORKED_PREDICTIONS = {
    "name": "PERSON",
    "email": "EMAIL_ADDRESS",
    "phone": "PERSON",
    "age": "PERSON",
}


def worked_results_df() -> pd.DataFrame:
    return structured_analysis_to_results_df(
        WORKED_PREDICTIONS, WORKED_GROUND_TRUTH, table_id="customers"
    )


def test_adapter_builds_one_row_per_ground_truth_column():
    df = worked_results_df()

    assert list(df.columns) == ["table_id", "column", "annotation", "prediction"]
    assert df["column"].tolist() == list(WORKED_GROUND_TRUTH)
    assert df["table_id"].unique().tolist() == ["customers"]
    # Absent prediction (ssn) and NON_PII ground truth both become "O".
    by_column = df.set_index("column")
    assert by_column.loc["ssn", "prediction"] == "O"
    assert by_column.loc["age", "annotation"] == "O"
    assert by_column.loc["order_id", "prediction"] == "O"


def test_adapter_accepts_analysis_object_and_non_pii_prediction():
    analysis = SimpleNamespace(entity_mapping={"name": "PERSON", "age": "NON_PII"})
    df = structured_analysis_to_results_df(
        analysis,
        {"name": "PERSON", "age": "NON_PII"},
        table_id="customers",
    )

    assert df["prediction"].tolist() == ["PERSON", "O"]
    assert df["annotation"].tolist() == ["PERSON", "O"]


def test_adapter_raises_on_predicted_column_missing_from_ground_truth():
    with pytest.raises(ValueError, match="missing from the ground truth"):
        structured_analysis_to_results_df(
            {"name": "PERSON", "surprise": "EMAIL_ADDRESS"},
            {"name": "PERSON"},
            table_id="customers",
        )


def test_worked_example_binary_scores():
    result = StructuredEvaluator().calculate_score_on_df(worked_results_df())

    # 3 of 4 PII columns flagged; age is the one false positive.
    assert result.pii_true_positives == 3
    assert result.pii_false_positives == 1
    assert result.pii_false_negatives == 1
    assert result.pii_precision == pytest.approx(0.75)
    assert result.pii_recall == pytest.approx(0.75)
    assert result.pii_f == pytest.approx(0.75)


def test_worked_example_hierarchical_scores():
    mapper = CanonicalMapper()
    mapper.analyze(worked_results_df())
    mapped = mapper.get_mapped_results_dataframe()

    scores = StructuredEvaluator().calculate_hierarchical_scores(mapped, beta=2)

    # ADR-004 worked-example table. The single number per level is
    # micro-averaged from the per-type counts; the binary pii_* aggregate
    # (any type counts as flagged) is 0.75 at every level.
    expected = {"binary": (3, 1, 1), "branch": (2, 2, 2), "detailed": (2, 2, 2)}
    for level, (tp, fp, fn) in expected.items():
        result = scores[level]
        assert sum(m.true_positives for m in result.per_type.values()) == tp, level
        assert sum(m.false_positives for m in result.per_type.values()) == fp, level
        assert sum(m.false_negatives for m in result.per_type.values()) == fn, level
        assert result.pii_precision == pytest.approx(0.75), level
        assert result.pii_recall == pytest.approx(0.75), level


def test_skip_word_column_names_are_scored():
    # address/zip/name/age are default token skip words; as column names the
    # errors on them must still count (ADR-004: keeping the defaults would
    # lift this table to a perfect score).
    ground_truth = {
        "name": "PERSON",
        "address": "PHONE_NUMBER",
        "zip": "US_SSN",
        "age": "NON_PII",
    }
    predictions = {"name": "PERSON", "address": "PERSON", "age": "PERSON"}
    df = structured_analysis_to_results_df(
        predictions, ground_truth, table_id="customers"
    )

    result = StructuredEvaluator().calculate_score_on_df(df)

    assert result.pii_true_positives == 2
    assert result.pii_false_positives == 1
    assert result.pii_false_negatives == 1
    assert result.pii_recall == pytest.approx(2 / 3)


def test_two_tables_with_same_column_names_stay_separate():
    ground_truth = {"name": "PERSON", "email": "EMAIL_ADDRESS"}
    df = pd.concat(
        [
            structured_analysis_to_results_df(
                {"name": "PERSON", "email": "EMAIL_ADDRESS"},
                ground_truth,
                table_id="customers",
            ),
            structured_analysis_to_results_df(
                {"name": "PERSON"},
                ground_truth,
                table_id="employees",
            ),
        ],
        ignore_index=True,
    )

    result = StructuredEvaluator().calculate_score_on_df(df)

    assert result.pii_annotated == 4
    assert result.pii_true_positives == 3
    assert result.pii_false_negatives == 1
    assert result.pii_recall == pytest.approx(0.75)
    # The missed column is identifiable in the errors.
    assert [error.token for error in result.model_errors] == ["email"]


def test_json_dot_paths_and_list_valued_key_miss():
    # ADR-004 JSON example: city/zip/phones absent from the mapping score
    # as false negatives; order_id is a false positive.
    ground_truth = {
        "customer.name": "PERSON",
        "customer.email": "EMAIL_ADDRESS",
        "customer.address.street": "STREET_ADDRESS",
        "customer.address.city": "CITY",
        "customer.address.zip": "ZIP_CODE",
        "order_id": "NON_PII",
        "phones": "PHONE_NUMBER",
    }
    predictions = {
        "customer.name": "PERSON",
        "customer.email": "EMAIL_ADDRESS",
        "customer.address.street": "PERSON",
        "order_id": "DATE_TIME",
    }
    df = structured_analysis_to_results_df(
        predictions, ground_truth, table_id="order_1"
    )

    result = StructuredEvaluator().calculate_score_on_df(df)

    assert result.pii_annotated == 6
    assert result.pii_true_positives == 3
    assert result.pii_false_positives == 1
    assert result.pii_false_negatives == 3


def test_per_type_metrics_count_columns():
    result = StructuredEvaluator().calculate_score_on_df(worked_results_df())

    person = result.per_type["PERSON"]
    assert person.num_annotated == 1
    assert person.num_predicted == 3  # name, phone, age
    assert person.true_positives == 1
    assert person.false_positives == 2
    assert result.per_type["US_SSN"].false_negatives == 1
