"""Unit tests for merge_adjacent (openmed_recipe.py)."""

import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent))

from openmed_recipe import merge_adjacent


def span(text, sub, entity_type, score=0.9, start=None):
    start = text.index(sub) if start is None else start
    return SimpleNamespace(
        start=start, end=start + len(sub), entity_type=entity_type, score=score
    )


def texts(results, text):
    return [(r.entity_type, text[r.start : r.end]) for r in results]


def test_first_last_name_merges():
    text = "John Smith lives here"
    results = [span(text, "John", "PERSON"), span(text, "Smith", "PERSON")]
    assert texts(merge_adjacent(results, text), text) == [("PERSON", "John Smith")]


def test_hyphenated_locations_do_not_merge():
    text = "Paris-London train"
    results = [span(text, "Paris", "LOCATION"), span(text, "London", "LOCATION")]
    assert texts(merge_adjacent(results, text), text) == [
        ("LOCATION", "Paris"),
        ("LOCATION", "London"),
    ]


def test_names_on_consecutive_lines_do_not_merge():
    text = "John Smith\nJane Doe"
    results = [span(text, "John Smith", "PERSON"), span(text, "Jane Doe", "PERSON")]
    assert len(merge_adjacent(results, text)) == 2


def test_address_lines_merge():
    text = "123 Main St\nSeattle"
    results = [span(text, "123 Main St", "LOCATION"), span(text, "Seattle", "LOCATION")]
    assert texts(merge_adjacent(results, text), text) == [
        ("LOCATION", "123 Main St\nSeattle")
    ]


def test_different_types_do_not_merge():
    text = "Seattle 2024"
    results = [span(text, "Seattle", "LOCATION"), span(text, "2024", "DATE_TIME")]
    assert len(merge_adjacent(results, text)) == 2


def test_wide_gap_does_not_merge():
    text = "John  Smith"
    results = [span(text, "John", "PERSON"), span(text, "Smith", "PERSON")]
    assert len(merge_adjacent(results, text)) == 2


def test_input_not_mutated_and_score_is_max():
    text = "John Smith"
    first = span(text, "John", "PERSON", score=0.7)
    second = span(text, "Smith", "PERSON", score=0.95)
    merged = merge_adjacent([first, second], text)
    assert merged[0].score == 0.95
    assert first.end == 4 and second.start == 5


def test_comma_gap_merges_city_state():
    text = "Seattle,WA"
    results = [span(text, "Seattle", "LOCATION"), span(text, "WA", "LOCATION")]
    assert texts(merge_adjacent(results, text), text) == [("LOCATION", "Seattle,WA")]
