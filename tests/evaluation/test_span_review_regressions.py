"""Regressions for span identity and prediction accounting."""

import pandas as pd
import pytest

from presidio_evaluator.entity_mapping import CanonicalMapper
from presidio_evaluator.entity_mapping.data_objects import (
    ANNOTATION_SPAN_ID,
    PREDICTION_SPAN_ID,
)
from presidio_evaluator.evaluation import ErrorType, EvaluationResult, SpanEvaluator
from tests.helpers import make_results_df as make_df


@pytest.mark.parametrize("column", ["pred_a", "custom_gold"])
def test_arbitrary_label_columns_are_rejected(column):
    df = make_df(["John", "Smith", "32"], ["NAME"] * 3, ["NAME", "NAME", "AGE"])
    df[column] = ["PII"] * 3
    with pytest.raises(ValueError, match="Unsupported label column"):
        SpanEvaluator(skip_words=[])._create_spans(df, column)


@pytest.mark.parametrize("id_column", [ANNOTATION_SPAN_ID, PREDICTION_SPAN_ID])
def test_missing_span_id_column_raises(id_column):
    df = make_df(["John", "32"], ["NAME", "AGE"], ["NAME", "AGE"]).drop(
        columns=[id_column]
    )
    with pytest.raises(ValueError, match=id_column):
        SpanEvaluator().calculate_score_on_df(df)


def test_mapper_derives_ids_from_finest_labels_when_missing():
    raw = make_df(
        ["John", "Smith", "32", ",", "Ana"],
        ["NAME", "NAME", "AGE", "O", "NAME"],
        ["NAME", "NAME", "AGE", "O", "NAME"],
    ).drop(columns=[ANNOTATION_SPAN_ID, PREDICTION_SPAN_ID])
    mapper = CanonicalMapper()
    mapper.analyze(raw)
    mapped = mapper.get_mapped_results_dataframe()
    for level in ("binary", "branch", "detailed"):
        df = mapped.get_level(level)
        assert df[ANNOTATION_SPAN_ID].tolist() == [0, 0, 1, None, 2]
        gold, predictions = SpanEvaluator()._process_sentence_spans(df)
        assert len(gold) == len(predictions) == 3


@pytest.mark.parametrize(
    "labels",
    [
        ["NAME", "AGE", "EMAIL_ADDRESS"],
        # FIRSTNAME and LASTNAME both resolve to NAME at the detailed level.
        ["FIRSTNAME", "LASTNAME", "AGE"],
    ],
)
def test_adjacent_spans_without_ids_stay_separate_at_every_level(labels):
    raw = make_df(["John", "Smith", "32"], labels, labels).drop(
        columns=[ANNOTATION_SPAN_ID, PREDICTION_SPAN_ID]
    )
    mapper = CanonicalMapper()
    mapper.analyze(raw)
    mapped = mapper.get_mapped_results_dataframe()
    for level in ("binary", "branch", "detailed"):
        gold, predictions = SpanEvaluator(skip_words=[])._process_sentence_spans(
            mapped.get_level(level)
        )
        assert len(gold) == len(predictions) == 3


def test_span_ids_use_sentence_positions_not_dataframe_index():
    df = make_df(["32", "John"], ["AGE", "NAME"], ["O", "O"])
    df.index = [100, 400]
    spans = SpanEvaluator(skip_words=[])._create_spans(df, "annotation")
    assert [(s.entity_value, s.token_start, s.token_end) for s in spans] == [
        ("32", 0, 1),
        ("John", 1, 2),
    ]


@pytest.mark.parametrize("level", ["binary", "branch"])
@pytest.mark.parametrize(
    "tokens, labels, gold_ids, pred_ids, expected",
    [
        (["John", "Smith"], ["FIRST_NAME", "LAST_NAME"], [0, 1], [0, 0], (0, 1, 2)),
        (["Alice", "Bob"], ["PERSON"] * 2, [0, 1], [0, 0], (0, 1, 2)),
        (["John", "Smith"], ["FIRST_NAME", "LAST_NAME"], [0, 1], [0, 1], (2, 0, 0)),
        (["John", "Smith"], ["PERSON"] * 2, [0, 0], [0, 0], (1, 0, 0)),
    ],
)
def test_full_token_coverage_preserves_entity_boundaries(
    level, tokens, labels, gold_ids, pred_ids, expected
):
    raw = make_df(tokens, labels, ["PERSON"] * 2)
    raw[ANNOTATION_SPAN_ID] = gold_ids
    raw[PREDICTION_SPAN_ID] = pred_ids
    mapper = CanonicalMapper()
    mapper.analyze(raw)
    df = mapper.get_mapped_results_dataframe().get_level(level)
    assert df["annotation"].tolist() == df["prediction"].tolist()
    result = SpanEvaluator(skip_words=[]).calculate_score_on_df(df, level="entity")
    (counts,) = result.per_type.values()
    assert (
        counts.true_positives,
        counts.false_positives,
        counts.false_negatives,
    ) == expected


@pytest.mark.parametrize("char_based", [False, True])
@pytest.mark.parametrize("threshold", [0.5, 1.0])
@pytest.mark.parametrize("level", ["binary", "branch", "detailed"])
def test_one_prediction_over_two_gold_spans_counted_once(char_based, threshold, level):
    raw = make_df(["John", "Smith", "32"], ["NAME", "NAME", "AGE"], ["NAME"] * 3)
    mapper = CanonicalMapper()
    mapper.analyze(raw)
    df = mapper.get_mapped_results_dataframe().get_level(level)
    evaluator = SpanEvaluator(iou_threshold=threshold, char_based=char_based)
    gold, predictions = evaluator._process_sentence_spans(df)
    assert len(gold) == 2
    assert len(predictions) == 1

    result = evaluator.calculate_score_on_df(df, level="both")
    expected_tp = int(threshold == 0.5)
    assert result.pii_annotated == 2
    assert result.pii_predicted == 1
    assert result.pii_true_positives == expected_tp
    assert result.pii_false_positives == 1 - expected_tp
    assert result.pii_false_negatives == 2 - expected_tp
    assert result.pii_precision == expected_tp
    assert result.pii_recall == expected_tp / 2
    assert sum(m.num_predicted for m in result.per_type.values()) == 1
    assert sum(m.true_positives for m in result.per_type.values()) == expected_tp
    assert sum(m.false_positives for m in result.per_type.values()) == 1 - expected_tp
    assert sum(m.false_negatives for m in result.per_type.values()) == 2 - expected_tp

    entity_result = evaluator.calculate_score_on_df(df, level="entity")
    assert sum(e.error_type == ErrorType.FP for e in entity_result.model_errors) == (
        1 - expected_tp
    )
    assert sum(e.error_type == ErrorType.FN for e in entity_result.model_errors) == (
        2 - expected_tp
    )
    assert (
        sum(
            count for (ann, pred), count in entity_result.results.items() if pred != "O"
        )
        == 1
    )


@pytest.mark.parametrize("reverse_gold", [False, True])
@pytest.mark.parametrize("per_type", [False, True])
def test_small_early_overlap_cannot_steal_later_true_positive(reverse_gold, per_type):
    evaluator = SpanEvaluator(iou_threshold=0.75, skip_words=[])
    df = make_df(["32", "John", "Smith"], ["PII"] * 3, ["PII"] * 3)
    df[ANNOTATION_SPAN_ID] = [0, 1, 1]
    df[PREDICTION_SPAN_ID] = [0, 0, 0]
    gold, predictions = evaluator._process_sentence_spans(df)
    if reverse_gold:
        gold.reverse()
    result = evaluator._match_predictions_with_annotations(
        gold, predictions, EvaluationResult(), per_type=per_type
    )
    if per_type:
        metrics = result.per_type["PII"]
        assert (
            metrics.true_positives,
            metrics.false_positives,
            metrics.false_negatives,
        ) == (1, 0, 1)
        assert metrics.num_predicted == 1
    else:
        assert (
            result.pii_true_positives,
            result.pii_false_positives,
            result.pii_false_negatives,
        ) == (1, 0, 1)
        assert result.pii_predicted == 1


@pytest.mark.parametrize("reverse_gold", [False, True])
@pytest.mark.parametrize("char_based", [False, True])
def test_prediction_cannot_be_true_positive_for_two_gold_spans(
    reverse_gold, char_based
):
    """A prediction is assigned once, with ties going to the earliest gold."""
    evaluator = SpanEvaluator(iou_threshold=0.4, char_based=char_based, skip_words=[])
    df = make_df(["John", "Mary"], ["PII"] * 2, ["PII"] * 2)
    df[ANNOTATION_SPAN_ID] = [0, 1]
    df[PREDICTION_SPAN_ID] = [0, 0]
    gold, predictions = evaluator._process_sentence_spans(df)
    assert len(gold) == 2
    assert len(predictions) == 1
    if reverse_gold:
        gold.reverse()
    result = evaluator._match_predictions_with_annotations(
        gold, predictions, EvaluationResult()
    )
    metrics = result.per_type["PII"]
    assert metrics.num_predicted == 1
    assert metrics.num_annotated == 2
    assert metrics.true_positives == 1
    assert metrics.false_positives == 0
    assert metrics.false_negatives == 1
    assert len(result.model_errors) == 1
    assert result.model_errors[0].error_type == ErrorType.FN
    assert result.model_errors[0].start == 5
    assert result.results == {("PII", "PII"): 1, ("PII", "O"): 1}


@pytest.mark.parametrize("char_based", [False, True])
@pytest.mark.parametrize("level", ["entity", "both"])
def test_wrong_type_prediction_covering_two_annotations_claims_one_cell(
    char_based, level
):
    df = make_df(["John", "Mary"], ["NAME"] * 2, ["LOCATION"] * 2)
    df[ANNOTATION_SPAN_ID] = [0, 1]
    result = SpanEvaluator(
        iou_threshold=0.4, char_based=char_based, skip_words=[]
    ).calculate_score_on_df(df, level=level)

    assert result.results == {("NAME", "LOCATION"): 1, ("NAME", "O"): 1}
    assert result.per_type["NAME"].num_annotated == 2
    assert result.per_type["NAME"].true_positives == 0
    assert result.per_type["NAME"].false_negatives == 2
    assert result.per_type["LOCATION"].num_predicted == 1
    assert result.per_type["LOCATION"].false_positives == 1
    assert sum(e.error_type == ErrorType.WrongEntity for e in result.model_errors) == 1
    assert sum(e.error_type == ErrorType.FN for e in result.model_errors) == 2
    assert sum(e.error_type == ErrorType.FP for e in result.model_errors) == 1


def test_qualifying_same_type_match_preferred_over_wrong_type_overlap():
    evaluator = SpanEvaluator(iou_threshold=0.25, skip_words=[])
    df = make_df(["32", "John"], ["AGE", "NAME"], ["AGE"] * 2)
    result = evaluator.calculate_score_on_df(df, level="entity")
    assert result.per_type["AGE"].true_positives == 1
    assert result.per_type["AGE"].num_predicted == 1
    assert result.per_type["AGE"].false_positives == 0
    assert result.per_type["NAME"].false_negatives == 1


@pytest.mark.parametrize("char_based", [False, True])
def test_shared_prediction_in_multiple_overlap_group_not_counted_again(char_based):
    raw = make_df(
        ["John", "Smith", "32", "44"],
        ["NAME", "NAME", "AGE", "AGE"],
        ["NAME", "NAME", "NAME", "AGE"],
    )
    mapper = CanonicalMapper()
    mapper.analyze(raw)
    df = mapper.get_mapped_results_dataframe().binary
    result = SpanEvaluator(
        iou_threshold=1.0, char_based=char_based, skip_words=[]
    ).calculate_score_on_df(df)
    assert result.pii_predicted == 2
    assert result.pii_false_positives == 2
    assert result.pii_false_negatives == 2
    assert result.per_type["PII"].num_predicted == 2
    assert result.per_type["PII"].false_positives == 2


def test_fragments_jointly_covering_one_gold_span_each_enter_num_predicted():
    """Fragments that jointly cover an annotation are all credited.

    The annotation is one recall hit; each fragment is a separate prediction
    span in ``num_predicted`` and none is a false positive.
    """
    df = make_df(
        ["New", "York", "Mets"],
        ["ORGANIZATION"] * 3,
        ["ORGANIZATION", "O", "ORGANIZATION"],
    )
    result = SpanEvaluator(
        iou_threshold=0.5, char_based=False, skip_words=[]
    ).calculate_score_on_df(df, level="entity")
    metrics = result.per_type["ORGANIZATION"]
    assert metrics.num_annotated == metrics.true_positives == 1
    assert metrics.num_predicted == 2
    assert metrics.false_positives == metrics.false_negatives == 0
    assert metrics.precision == metrics.recall == 1.0


def test_mapper_passes_span_ids_through_every_level():
    raw = make_df(
        ["John", "Smith", ",", "32"],
        ["NAME", "NAME", "O", "AGE"],
        ["FIRSTNAME", "LASTNAME", "O", "AGE"],
    )
    before = raw.copy(deep=True)
    mapper = CanonicalMapper()
    mapper.analyze(raw)
    mapped = mapper.get_mapped_results_dataframe()
    for level in ("original", "binary", "branch", "detailed"):
        df = mapped.get_level(level)
        assert list(df.columns) == list(raw.columns)
        assert df[ANNOTATION_SPAN_ID].tolist() == [0, 0, None, 1]
        assert df[PREDICTION_SPAN_ID].tolist() == [0, 1, None, 2]
        if level != "original":
            gold, predictions = SpanEvaluator()._process_sentence_spans(df)
            assert len(gold) == 2
            assert len(predictions) == 3
    pd.testing.assert_frame_equal(raw, before)
    pd.testing.assert_frame_equal(mapped.original, raw)
    assert mapped.detailed["prediction"].tolist() == ["NAME", "NAME", "O", "AGE"]


def test_model_errors_carry_the_sentence_id():
    evaluator = SpanEvaluator(iou_threshold=0.5, skip_words=[])
    df = pd.concat(
        [
            make_df(["John", "runs"], ["PERSON", "O"], ["O", "O"], sentence_id=7),
            make_df(["Paris", "runs"], ["O", "O"], ["LOCATION", "O"], sentence_id=9),
        ],
        ignore_index=True,
    )
    result = evaluator.calculate_score_on_df(df)
    errors = {e.error_type: e.sample_id for e in result.model_errors}
    assert errors == {ErrorType.FN: 7, ErrorType.FP: 9}
    assert all(type(e.sample_id) is int for e in result.model_errors)


def test_title_only_span_is_scored_with_default_skip_words():
    evaluator = SpanEvaluator(iou_threshold=0.75)
    df = make_df(["Mr.", "Smith"], ["TITLE", "PERSON"], ["TITLE", "PERSON"])
    result = evaluator.calculate_score_on_df(df)
    assert result.per_type["TITLE"].num_annotated == 1
    assert result.per_type["TITLE"].true_positives == 1


def _fragmented_df(tokens, gold_label, fragment_ids, start_indices=None):
    """Gold spans every non-O token; each prediction fragment has its own id."""
    annotations = ["O" if f is None else gold_label for f in fragment_ids]
    df = make_df(tokens, annotations, annotations)
    df[PREDICTION_SPAN_ID] = fragment_ids
    if start_indices is not None:
        df["start_indices"] = start_indices
    return df


def _name_with_suffix_df(suffix):
    raw = make_df(
        ["Alexander", "Christopher", "Montgomery", "J", *suffix],
        ["NAME"] * 4 + ["O"] * len(suffix),
        ["FIRSTNAME"] * 3 + ["LASTNAME"] * (1 + len(suffix)),
    )
    mapper = CanonicalMapper()
    mapper.analyze(raw)
    return mapper.get_mapped_results_dataframe()


@pytest.mark.parametrize(
    ("char_based", "threshold", "suffix", "expected_fp"),
    [
        (True, 0.9, ["Smith"], 1),
        (True, 0.9, ["Li"], 1),
        (False, 0.75, ["Smith", "Jr"], 1),
        (True, 0.9, [], 0),
    ],
    ids=[
        "group-fails",
        "group-passes-but-single-is-higher",
        "token-exact-threshold",
        "group-is-higher",
    ],
)
def test_credit_only_the_higher_of_group_and_best_individual(
    char_based, threshold, suffix, expected_fp
):
    mapped = _name_with_suffix_df(suffix)
    evaluator = SpanEvaluator(char_based=char_based, iou_threshold=threshold)
    for level in ("binary", "branch", "detailed"):
        df = mapped.get_level(level)
        result = evaluator.calculate_score_on_df(df, level="both")
        label = df["annotation"].iloc[0]
        metrics = result.per_type[label]
        assert metrics.num_predicted == result.pii_predicted == 2
        assert metrics.true_positives == result.pii_true_positives == 1
        assert metrics.false_negatives == result.pii_false_negatives == 0
        assert metrics.false_positives == result.pii_false_positives == expected_fp
        assert result.results[(label, label)] == 1
        assert result.results.get(("O", label), 0) == expected_fp
        assert [(e.error_type, e.full_text) for e in result.model_errors] == [
            (ErrorType.FP, " ".join(["J", *suffix]))
        ] * expected_fp


def test_fn_cites_best_individual_when_it_beats_failing_group():
    df = _name_with_suffix_df(["Smith"]).get_level("detailed")
    result = SpanEvaluator(char_based=True, iou_threshold=0.95).calculate_score_on_df(
        df
    )
    metrics = result.per_type[df["annotation"].iloc[0]]
    assert (metrics.true_positives, metrics.false_negatives) == (0, 1)
    assert metrics.false_positives == metrics.num_predicted == 2
    [fn] = [e for e in result.model_errors if e.error_type == ErrorType.FN]
    assert "iou=0.94" in fn.explanation


def test_credit_second_span_when_it_beats_group_and_first():
    df = make_df(
        ["Today", "we", "met", "Mr", "John", "Smith"],
        ["O", "O", "O", "NAME", "NAME", "NAME"],
        ["NAME"] * 6,
    )
    df[PREDICTION_SPAN_ID] = [0, 0, 0, 0, 1, 1]
    result = SpanEvaluator(
        char_based=False, iou_threshold=0.65, skip_words=[]
    ).calculate_score_on_df(df, level="both")
    m = result.per_type["NAME"]
    assert (m.num_predicted, m.true_positives, m.false_negatives) == (2, 1, 0)
    assert m.false_positives == 1
    assert [(e.error_type, e.full_text) for e in result.model_errors] == [
        (ErrorType.FP, "Today we met Mr")
    ]


@pytest.mark.parametrize(
    ("suffix", "expected_o_cell", "expected_iou"),
    [(["Smith"], 1, "0.94"), (["Li"], 1, "0.94"), ([], 0, "1.00")],
    ids=["group-fails", "group-passes-but-single-is-higher", "group-is-higher"],
)
def test_wrong_type_scored_with_higher_of_group_and_best_individual(
    suffix, expected_o_cell, expected_iou
):
    tokens = ["Alexander", "Christopher", "Montgomery", "J", *suffix]
    df = make_df(tokens, ["NAME"] * 4 + ["O"] * len(suffix), ["LOCATION"] * len(tokens))
    df[PREDICTION_SPAN_ID] = [0, 0, 0] + [1] * (1 + len(suffix))
    result = SpanEvaluator(
        char_based=True, iou_threshold=0.9, skip_words=[]
    ).calculate_score_on_df(df, level="entity")

    assert result.results[("NAME", "LOCATION")] == 1
    assert result.results.get(("NAME", "O"), 0) == 0
    assert result.results.get(("O", "LOCATION"), 0) == expected_o_cell
    assert result.per_type["LOCATION"].false_positives == 2
    [wrong] = [e for e in result.model_errors if e.error_type == ErrorType.WrongEntity]
    assert f"iou={expected_iou}" in wrong.explanation


@pytest.mark.parametrize(
    ("threshold", "expected_wrong"), [(0.65, 1), (0.7, 0)], ids=["hit", "no-hit"]
)
def test_fn_cites_strongest_wrong_type_not_first_overlap(threshold, expected_wrong):
    tokens = ["Today", "we", "met", "Mr", "John", "Smith"]
    df = make_df(tokens, ["O"] * 3 + ["NAME"] * 3, ["LOCATION"] * len(tokens))
    df[PREDICTION_SPAN_ID] = [0, 0, 0, 0, 1, 1]
    result = SpanEvaluator(
        char_based=False, iou_threshold=threshold, skip_words=[]
    ).calculate_score_on_df(df, level="entity")

    [fn] = [e for e in result.model_errors if e.error_type == ErrorType.FN]
    assert "iou with LOCATION=0.67" in fn.explanation
    wrong = [e for e in result.model_errors if e.error_type == ErrorType.WrongEntity]
    assert len(wrong) == expected_wrong
    assert all("iou=0.67" in e.explanation for e in wrong)


@pytest.mark.parametrize(
    ("tokens", "fragment_ids", "start_indices"),
    [
        (["I", "met", "Li", "Na", "today"], [None, None, 0, 1, None], None),
        (["moved", "to", "New", "York"], [None, None, 0, 1], None),
        (
            ["I", "met", "Li", "Na", "today"],
            [None, None, 0, 1, None],
            [0, 2, 6, 10, 13],
        ),
    ],
    ids=["short-name", "eight-chars", "double-space"],
)
def test_adjacent_fragments_covering_an_annotation_match_at_default_threshold(
    tokens, fragment_ids, start_indices
):
    """Whitespace between adjacent fragments is covered, with no phantom char."""
    df = _fragmented_df(tokens, "PERSON", fragment_ids, start_indices)
    metrics = (
        SpanEvaluator(char_based=True, skip_words=[])
        .calculate_score_on_df(df, level="entity")
        .per_type["PERSON"]
    )
    assert metrics.true_positives == metrics.num_annotated == 1
    assert metrics.num_predicted == 2
    assert metrics.false_positives == metrics.false_negatives == 0


@pytest.mark.parametrize(
    ("fragment_ids", "single_ids"),
    [
        ([0, 1, None], [0, 0, None]),
        ([0, None, 1], None),
    ],
    ids=["adjacent", "missing-middle-token"],
)
def test_combined_char_iou_only_bridges_adjacent_fragments(fragment_ids, single_ids):
    """Adjacent fragments equal one span over the same tokens; a gap stays open."""
    evaluator = SpanEvaluator(char_based=True, skip_words=[])
    tokens = ["12", "Baker", "Street"]
    df = _fragmented_df(tokens, "ADDRESS", [0, 0, 0])
    df["prediction"] = ["O" if f is None else "ADDRESS" for f in fragment_ids]
    df[PREDICTION_SPAN_ID] = fragment_ids
    (gold,), fragments = evaluator._process_sentence_spans(df)
    combined = evaluator._calculate_combined_iou(gold, fragments)
    # Gold "12 Baker Street" is 15 chars; both cases cover 8 of them.
    assert combined == pytest.approx(8 / 15)
    if single_ids is not None:
        df[PREDICTION_SPAN_ID] = single_ids
        _, (single,) = evaluator._process_sentence_spans(df)
        assert combined == pytest.approx(
            evaluator.calculate_iou(gold, single, char_based=True)
        )


@pytest.mark.parametrize(
    ("tokens", "fragment_ids", "expected"),
    [
        (["at", "Bank", "of", "America"], [None, 0, 1, 2], (1, 0, 0)),
        (["at", "Bank", "of", "the", "America"], [None, 0, 1, 2, 3], (1, 0, 0)),
        (["at", "Bank", "of", "America"], [None, 0, None, 1], (0, 1, 2)),
    ],
    ids=["skip-word-fragment", "two-skip-word-fragments", "skip-word-unpredicted"],
)
def test_skip_word_only_fragment_keeps_neighbours_adjacent(
    tokens, fragment_ids, expected
):
    """A predicted skip-word fragment bridges its neighbours; an O skip word doesn't."""
    gold = ["O"] + ["ORGANIZATION"] * (len(tokens) - 1)
    df = make_df(
        tokens, gold, ["O" if f is None else "ORGANIZATION" for f in fragment_ids]
    )
    df[PREDICTION_SPAN_ID] = fragment_ids
    evaluator = SpanEvaluator(char_based=True)
    # Spans keep the token range of their own tokens.
    _, predictions = evaluator._process_sentence_spans(df)
    assert [(s.token_start, s.token_end) for s in predictions] == [
        (1, 2),
        (len(tokens) - 1, len(tokens)),
    ]
    metrics = evaluator.calculate_score_on_df(df, level="entity").per_type[
        "ORGANIZATION"
    ]
    tp, fn, fp = expected
    assert (metrics.true_positives, metrics.false_negatives) == (tp, fn)
    assert metrics.false_positives == fp
    assert metrics.num_predicted == 2
