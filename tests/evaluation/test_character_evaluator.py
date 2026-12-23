import inspect
import logging
import math

import pandas as pd
import pytest

from presidio_evaluator import InputSample, Span
from presidio_evaluator.entity_mapping import CanonicalMapper
from presidio_evaluator.entity_mapping.data_objects import MappedResults
from presidio_evaluator.evaluation import CharacterEvaluator, ErrorType
from presidio_evaluator.span_to_tag import split_scheme_prefix
from tests.mocks import MockSpansModel


def _run_offsets(tokens, labels, start_indices):
    """Span offsets per token, from contiguous same-label runs.

    Mirrors what predict_dataset writes for tag-derived spans: first token
    start to last token end, internal whitespace included.
    """
    offsets = [(None, None)] * len(tokens)
    i = 0
    while i < len(tokens):
        _, label = split_scheme_prefix(labels[i])
        if label == "O":
            i += 1
            continue
        j = i
        while j + 1 < len(tokens) and split_scheme_prefix(labels[j + 1])[1] == label:
            j += 1
        interval = (start_indices[i], start_indices[j] + len(tokens[j]))
        for k in range(i, j + 1):
            offsets[k] = interval
        i = j + 1
    return offsets


def make_df(tokens, annotation, prediction, start_indices=None, sentence_id=0):
    if start_indices is None:
        start_indices = []
        position = 0
        for token in tokens:
            start_indices.append(position)
            position += len(token) + 1
    ann_offsets = _run_offsets(tokens, annotation, start_indices)
    pred_offsets = _run_offsets(tokens, prediction, start_indices)
    return pd.DataFrame(
        {
            "sentence_id": [sentence_id] * len(tokens),
            "token": tokens,
            "annotation": annotation,
            "prediction": prediction,
            "start_indices": start_indices,
            "annotation_start": [start for start, _ in ann_offsets],
            "annotation_end": [end for _, end in ann_offsets],
            "prediction_start": [start for start, _ in pred_offsets],
            "prediction_end": [end for _, end in pred_offsets],
        }
    )


@pytest.fixture
def evaluator():
    return CharacterEvaluator()


def test_exact_match_has_no_leakage_or_excess(evaluator):
    df = make_df(["John", "Doe"], ["PERSON", "PERSON"], ["PERSON", "PERSON"])
    result = evaluator.calculate_score_on_df(df)
    assert result.pii_recall == 1.0
    assert result.pii_precision == 1.0
    assert 1 - result.pii_recall == 0.0  # leakage
    assert 1 - result.pii_precision == 0.0  # excess
    # "John Doe" is 8 characters including the space inside the span.
    assert result.per_type["PERSON"].true_positives == 8


def test_missing_prediction_leaks_all_gold_characters(evaluator):
    df = make_df(["John"], ["PERSON"], ["O"])
    result = evaluator.calculate_score_on_df(df)
    assert result.pii_recall == 0.0
    assert result.pii_false_negatives == 4
    assert math.isnan(result.pii_precision)  # nothing predicted
    assert [e.error_type for e in result.model_errors] == [ErrorType.FN]


def test_partial_coverage_leaks_uncovered_characters_only(evaluator):
    # Gold "John Smith" (10 characters), prediction covers "John" only.
    df = make_df(["John", "Smith"], ["PERSON", "PERSON"], ["PERSON", "O"])
    result = evaluator.calculate_score_on_df(df)
    assert result.pii_annotated == 10
    assert result.pii_false_negatives == 6
    assert result.pii_recall == pytest.approx(4 / 10)


def test_over_prediction_counts_excess(evaluator):
    df = make_df(
        ["John", "visited", "Paris"],
        ["PERSON", "O", "LOCATION"],
        ["PERSON", "PERSON", "LOCATION"],
    )
    result = evaluator.calculate_score_on_df(df)
    assert result.pii_recall == 1.0
    # Predicted span "John visited" over-flags " visited" (8 characters).
    assert result.pii_false_positives == len(" visited")
    assert 1 - result.pii_precision == pytest.approx(8 / 17)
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


def test_entities_to_keep_ignores_other_types():
    evaluator = CharacterEvaluator(entities_to_keep=["PERSON"])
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


def test_missing_offset_column_raises(evaluator):
    df = make_df(["John"], ["PERSON"], ["PERSON"]).drop(columns=["prediction_start"])
    with pytest.raises(ValueError, match="prediction_start"):
        evaluator.calculate_score_on_df(df)


def test_labelled_token_without_offsets_raises(evaluator):
    # No silent fallback to whole-token coverage.
    df = make_df(["John"], ["PERSON"], ["PERSON"])
    df.loc[0, "prediction_start"] = None
    df.loc[0, "prediction_end"] = None
    with pytest.raises(ValueError, match="no prediction_start offset"):
        evaluator.calculate_score_on_df(df)


def test_suppressed_label_offsets_are_ignored(evaluator):
    # CanonicalMapper suppression relabels to "O" but leaves offsets in place.
    df = make_df(["John"], ["PERSON"], ["PERSON"])
    df.loc[0, "prediction"] = "O"
    result = evaluator.calculate_score_on_df(df)
    assert result.pii_recall == 0.0
    assert result.pii_predicted == 0


def test_bio_labels_are_scored_by_entity_type(evaluator):
    df = make_df(["John", "Doe"], ["B-PERSON", "I-PERSON"], ["B-PERSON", "I-PERSON"])
    result = evaluator.calculate_score_on_df(df)
    assert set(result.per_type) == {"PERSON"}
    assert result.pii_recall == 1.0


def test_no_span_id_columns_needed(evaluator):
    df = make_df(["John"], ["PERSON"], ["PERSON"])
    assert "annotation_span_id" not in df.columns
    assert evaluator.calculate_score_on_df(df).pii_recall == 1.0


def test_no_noop_parameters_or_skip_words_warning(caplog):
    assert "generic_entities" not in inspect.signature(CharacterEvaluator).parameters
    assert "skip_words" not in inspect.signature(CharacterEvaluator).parameters
    params = inspect.signature(CharacterEvaluator.calculate_score_on_df).parameters
    assert "allow_generic_entities" not in params
    with caplog.at_level(logging.WARNING):
        CharacterEvaluator()
    assert "skip words" not in caplog.text


def test_hierarchical_scores(evaluator):
    df = make_df(["John", "Paris"], ["PERSON", "LOCATION"], ["PERSON", "O"])
    mapped = MappedResults(original=df, binary=df, branch=df, detailed=df)
    scores = evaluator.calculate_hierarchical_scores(mapped)
    assert set(scores) == {"binary", "branch", "detailed"}
    assert scores["binary"].pii_recall == pytest.approx(4 / 9)


# ── True character-offset coverage through predict_dataset ──────────────────
# A prediction covering part of a token must score partial coverage, not
# full coverage of the labelled token.


def _score_spans(text, gold, predicted):
    """Gold/predicted as (entity_type, start, end); score via predict_dataset."""
    sample = InputSample(
        full_text=text,
        spans=[
            Span(
                entity_type=entity_type,
                entity_value=text[start:end],
                start_position=start,
                end_position=end,
            )
            for entity_type, start, end in gold
        ],
        create_tags_from_span=True,
    )
    model = MockSpansModel(
        spans=[
            [
                Span(
                    entity_type=entity_type,
                    entity_value=text[start:end],
                    start_position=start,
                    end_position=end,
                )
                for entity_type, start, end in predicted
            ]
        ]
    )
    results_df = model.predict_dataset([sample])
    return CharacterEvaluator().calculate_score_on_df(results_df), results_df


@pytest.mark.parametrize(
    ("text", "gold", "predicted", "covered", "annotated"),
    [
        # Email local part stays in the text: only "example.com" covered.
        (
            "john.smith@example.com",
            [("EMAIL_ADDRESS", 0, 22)],
            [("EMAIL_ADDRESS", 11, 22)],
            11,
            22,
        ),
        # Phone prefix only: "212-555" of "212-555-1234".
        (
            "212-555-1234",
            [("PHONE_NUMBER", 0, 12)],
            [("PHONE_NUMBER", 0, 7)],
            7,
            12,
        ),
        # "Maria Garcia" of "Maria Garcia-Lopez" (space inside the span counts).
        (
            "Maria Garcia-Lopez",
            [("PERSON", 0, 18)],
            [("PERSON", 0, 12)],
            12,
            18,
        ),
        # Leading space: every gold character covered.
        (
            " Maria Garcia-Lopez",
            [("PERSON", 1, 19)],
            [("PERSON", 0, 19)],
            18,
            18,
        ),
    ],
)
def test_partial_token_prediction_scores_partial_coverage(
    text, gold, predicted, covered, annotated
):
    result, _ = _score_spans(text, gold, predicted)
    assert result.pii_annotated == annotated
    assert result.pii_true_positives == covered
    assert result.pii_recall == pytest.approx(covered / annotated)
    assert 1 - result.pii_recall == pytest.approx(1 - covered / annotated)


def test_leading_space_counts_as_excess_not_leakage():
    result, _ = _score_spans(
        " Maria Garcia-Lopez", [("PERSON", 1, 19)], [("PERSON", 0, 19)]
    )
    assert result.pii_recall == 1.0
    assert result.pii_false_positives == 1
    assert result.pii_precision == pytest.approx(18 / 19)


def test_offsets_survive_canonical_mapping():
    _, results_df = _score_spans(
        "Maria Garcia-Lopez", [("PERSON", 0, 18)], [("PERSON", 0, 12)]
    )
    mapper = CanonicalMapper()
    mapper.analyze(results_df)
    mapped = mapper.get_mapped_results_dataframe()
    for level in ("binary", "branch", "detailed"):
        df = mapped.get_level(level)
        assert "prediction_start" in df.columns
        result = CharacterEvaluator().calculate_score_on_df(df)
        assert result.pii_recall == pytest.approx(12 / 18), level
    scores = CharacterEvaluator().calculate_hierarchical_scores(mapped)
    assert scores["branch"].pii_recall == pytest.approx(12 / 18)
