import math

import pandas as pd
import pytest

from presidio_evaluator.entity_mapping.data_objects import MappedResults
from presidio_evaluator.evaluation import CharacterEvaluator, ErrorType


def make_df(tokens, annotation, prediction, start_indices=None, sentence_id=0):
    if start_indices is None:
        start_indices = []
        position = 0
        for token in tokens:
            start_indices.append(position)
            position += len(token) + 1
    return pd.DataFrame(
        {
            "sentence_id": [sentence_id] * len(tokens),
            "token": tokens,
            "annotation": annotation,
            "prediction": prediction,
            "start_indices": start_indices,
        }
    )


@pytest.fixture
def evaluator():
    return CharacterEvaluator(skip_words=[])


def test_exact_match_has_no_leakage_or_excess(evaluator):
    df = make_df(["John", "Doe"], ["PERSON", "PERSON"], ["PERSON", "PERSON"])
    result = evaluator.calculate_score_on_df(df)
    assert result.pii_recall == 1.0
    assert result.pii_precision == 1.0
    assert 1 - result.pii_recall == 0.0  # leakage
    assert 1 - result.pii_precision == 0.0  # excess
    assert result.per_type["PERSON"].true_positives == 7  # characters, not tokens


def test_missing_prediction_leaks_all_gold_characters(evaluator):
    df = make_df(["John"], ["PERSON"], ["O"])
    result = evaluator.calculate_score_on_df(df)
    assert result.pii_recall == 0.0
    assert result.pii_false_negatives == 4
    assert math.isnan(result.pii_precision)  # nothing predicted
    assert [e.error_type for e in result.model_errors] == [ErrorType.FN]


def test_partial_coverage_leaks_uncovered_characters_only(evaluator):
    # Gold "John Smith" (10 token characters), prediction covers "John" only.
    df = make_df(["John", "Smith"], ["PERSON", "PERSON"], ["PERSON", "O"])
    result = evaluator.calculate_score_on_df(df)
    assert result.pii_annotated == 9
    assert result.pii_false_negatives == 5
    assert result.pii_recall == pytest.approx(4 / 9)


def test_over_prediction_counts_excess(evaluator):
    df = make_df(
        ["John", "visited", "Paris"],
        ["PERSON", "O", "LOCATION"],
        ["PERSON", "PERSON", "LOCATION"],
    )
    result = evaluator.calculate_score_on_df(df)
    assert result.pii_recall == 1.0
    assert result.pii_false_positives == len("visited")
    assert 1 - result.pii_precision == pytest.approx(7 / 16)
    assert [e.error_type for e in result.model_errors] == [ErrorType.FP]


def test_wrong_type_covers_binary_but_not_per_type(evaluator):
    df = make_df(["Paris"], ["LOCATION"], ["PERSON"])
    result = evaluator.calculate_score_on_df(df)
    # Binary: characters are covered, no leakage, no excess.
    assert result.pii_recall == 1.0
    assert result.pii_precision == 1.0
    # Per type: FP for PERSON, FN for LOCATION.
    assert result.per_type["PERSON"].false_positives == 5
    assert result.per_type["LOCATION"].false_negatives == 5
    assert result.results[("LOCATION", "PERSON")] == 5
    assert [e.error_type for e in result.model_errors] == [ErrorType.WrongEntity]


def test_aggregates_across_sentences(evaluator):
    df = pd.concat(
        [
            make_df(["John"], ["PERSON"], ["PERSON"], sentence_id=0),
            make_df(["Paris"], ["LOCATION"], ["O"], sentence_id=1),
        ],
        ignore_index=True,
    )
    result = evaluator.calculate_score_on_df(df)
    assert result.pii_annotated == 9
    assert result.pii_recall == pytest.approx(4 / 9)
    assert result.n == 9


def test_level_pii_skips_per_type(evaluator):
    df = make_df(["John"], ["PERSON"], ["PERSON"])
    result = evaluator.calculate_score_on_df(df, level="pii")
    assert result.pii_recall == 1.0
    assert not result.per_type


def test_level_entity_skips_binary(evaluator):
    df = make_df(["John"], ["PERSON"], ["O"])
    result = evaluator.calculate_score_on_df(df, level="entity")
    assert result.per_type["PERSON"].recall == 0.0
    assert result.pii_recall is None


def test_entities_to_keep_treats_other_types_as_o():
    evaluator = CharacterEvaluator(skip_words=[], entities_to_keep=["PERSON"])
    df = make_df(["John", "Paris"], ["PERSON", "LOCATION"], ["PERSON", "LOCATION"])
    result = evaluator.calculate_score_on_df(df)
    assert set(result.per_type) == {"PERSON"}
    assert result.pii_annotated == 4


def test_empty_df(evaluator):
    df = make_df([], [], [])
    result = evaluator.calculate_score_on_df(df)
    assert result.pii_annotated == 0
    assert math.isnan(result.pii_recall)
    assert math.isnan(result.pii_precision)


def test_missing_column_raises(evaluator):
    df = make_df(["John"], ["PERSON"], ["PERSON"]).drop(columns=["start_indices"])
    with pytest.raises(ValueError, match="start_indices"):
        evaluator.calculate_score_on_df(df)


def test_no_span_id_columns_needed(evaluator):
    # Unlike SpanEvaluator, character counting needs no span reconstruction.
    df = make_df(["John"], ["PERSON"], ["PERSON"])
    assert "annotation_span_id" not in df.columns
    assert evaluator.calculate_score_on_df(df).pii_recall == 1.0


def test_hierarchical_scores(evaluator):
    df = make_df(["John", "Paris"], ["PERSON", "LOCATION"], ["PERSON", "O"])
    mapped = MappedResults(original=df, binary=df, branch=df, detailed=df)
    scores = evaluator.calculate_hierarchical_scores(mapped)
    assert set(scores) == {"binary", "branch", "detailed"}
    assert scores["binary"].pii_recall == pytest.approx(4 / 9)
