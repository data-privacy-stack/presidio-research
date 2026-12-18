import pytest

from presidio_evaluator.data_objects import InputSample, Span
from presidio_evaluator.evaluation.coverage import calculate_coverage


def span(start, end, entity_type="PERSON"):
    return Span(
        entity_type=entity_type,
        entity_value="x" * (end - start),
        start_position=start,
        end_position=end,
    )


def test_exact_coverage_has_no_leakage_or_excess():
    result = calculate_coverage([[span(0, 4)]], [[span(0, 4)]])
    assert result.leakage == 0.0
    assert result.excess == 0.0
    assert result.character_recall == 1.0
    assert result.character_precision == 1.0


def test_missing_prediction_leaks_all_gold_characters():
    result = calculate_coverage([[span(0, 4)]], [[]])
    assert result.leakage == 1.0
    assert result.leaked_characters == 4
    assert result.excess == 0.0


def test_partial_coverage_leaks_uncovered_characters_only():
    result = calculate_coverage([[span(0, 10)]], [[span(0, 7)]])
    assert result.leakage == pytest.approx(0.3)
    assert result.excess == 0.0


def test_over_prediction_counts_excess():
    result = calculate_coverage([[span(2, 6)]], [[span(0, 10)]])
    assert result.leakage == 0.0
    assert result.excess == pytest.approx(0.6)
    assert result.excess_characters == 6


def test_wrong_type_still_covers_characters():
    gold = [[span(0, 5, "PERSON")]]
    predicted = [[span(0, 5, "LOCATION")]]
    result = calculate_coverage(gold, predicted)
    assert result.leakage == 0.0
    assert result.excess == 0.0


def test_overlapping_predictions_are_unioned():
    gold = [[span(0, 10)]]
    predicted = [[span(0, 6), span(4, 10), span(2, 8)]]
    result = calculate_coverage(gold, predicted)
    assert result.predicted_characters == 10
    assert result.leakage == 0.0
    assert result.excess == 0.0


def test_overlapping_gold_spans_are_unioned():
    result = calculate_coverage([[span(0, 6), span(4, 10)]], [[span(0, 10)]])
    assert result.gold_characters == 10
    assert result.leakage == 0.0


def test_aggregates_across_samples():
    gold = [[span(0, 4)], [span(0, 6)]]
    predicted = [[span(0, 4)], [span(0, 3)]]
    result = calculate_coverage(gold, predicted)
    assert result.gold_characters == 10
    assert result.leaked_characters == 3
    assert result.leakage == pytest.approx(0.3)


def test_accepts_input_samples():
    gold = [InputSample(full_text="John Doe", spans=[span(0, 4)])]
    predicted = [InputSample(full_text="John Doe", spans=[span(0, 8)])]
    result = calculate_coverage(gold, predicted)
    assert result.leakage == 0.0
    assert result.excess == pytest.approx(0.5)


def test_empty_inputs():
    result = calculate_coverage([], [])
    assert result.leakage == 0.0
    assert result.excess == 0.0
    assert result.gold_characters == 0
    assert result.predicted_characters == 0


def test_no_gold_with_predictions_is_all_excess():
    result = calculate_coverage([[]], [[span(0, 3)]])
    assert result.leakage == 0.0
    assert result.excess == 1.0


def test_length_mismatch_raises():
    with pytest.raises(ValueError, match="same length"):
        calculate_coverage([[span(0, 1)]], [])
