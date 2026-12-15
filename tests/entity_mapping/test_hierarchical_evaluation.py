"""Tests for BaseEvaluator.calculate_hierarchical_scores()."""

import pandas as pd
import pytest

from presidio_evaluator.entity_mapping import (
    CanonicalMapper,
    EntityHierarchy,
    MappedResults,
)
from presidio_evaluator.entity_mapping.data_objects import PREDICTION_SPAN_ID
from presidio_evaluator.evaluation import EvaluationResult
from presidio_evaluator.evaluation.span_evaluator import SpanEvaluator
from presidio_evaluator.evaluation.token_evaluator import TokenEvaluator
from tests.helpers import make_results_df, with_span_ids

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

_evaluator = SpanEvaluator()


def _make_results(annotations: list[str], predictions: list[str]) -> MappedResults:
    """Build MappedResults via the mapper from raw annotation/prediction lists."""
    n = max(len(annotations), len(predictions))
    annotations = list(annotations) + ["O"] * (n - len(annotations))
    predictions = list(predictions) + ["O"] * (n - len(predictions))
    df = pd.DataFrame(
        {
            "sentence_id": list(range(n)),
            "token": [f"tok{i}" for i in range(n)],
            "annotation": annotations,
            "prediction": predictions,
            "start_indices": list(range(n)),
        }
    )
    mapper = CanonicalMapper()
    mapper.analyze(with_span_ids(df))
    return mapper.get_mapped_results_dataframe()


def _make_single_sentence_results(
    annotations: list[str],
    predictions: list[str],
) -> MappedResults:
    """Build MappedResults where all tokens belong to one sentence."""
    df = pd.DataFrame(
        {
            "sentence_id": [0] * len(annotations),
            "token": [f"tok{i}" for i in range(len(annotations))],
            "annotation": annotations,
            "prediction": predictions,
            "start_indices": [i * 5 for i in range(len(annotations))],
        }
    )
    mapper = CanonicalMapper()
    mapper.analyze(with_span_ids(df))
    return mapper.get_mapped_results_dataframe()


# ---------------------------------------------------------------------------
# Return type
# ---------------------------------------------------------------------------


class TestReturnType:
    def test_returns_dict_with_three_keys(self):
        results = _make_results(["NAME", "O"], ["NAME", "O"])
        scores = _evaluator.calculate_hierarchical_scores(results)
        assert set(scores.keys()) == {"binary", "branch", "detailed"}

    def test_each_value_is_evaluation_result(self):
        results = _make_results(["NAME", "O"], ["NAME", "O"])
        scores = _evaluator.calculate_hierarchical_scores(results)
        for level in ("binary", "branch", "detailed"):
            assert isinstance(scores[level], EvaluationResult)

    def test_all_O_df(self):
        """No PII at all — function must not raise."""
        results = _make_results(["O", "O"], ["O", "O"])
        scores = _evaluator.calculate_hierarchical_scores(results)
        assert set(scores.keys()) == {"binary", "branch", "detailed"}

    def test_raises_for_plain_dataframe(self):
        """Passing a plain DataFrame should raise TypeError."""
        df = pd.DataFrame({"annotation": ["NAME"], "prediction": ["NAME"]})
        with pytest.raises(TypeError, match="MappedResults"):
            _evaluator.calculate_hierarchical_scores(df)


# ---------------------------------------------------------------------------
# binary — PII vs. O
# ---------------------------------------------------------------------------


class TestBinaryLevel:
    def test_perfect_pii_detection(self):
        """Model correctly identifies all PII tokens."""
        results = _make_results(
            ["NAME", "EMAIL_ADDRESS", "O"],
            ["NAME", "EMAIL_ADDRESS", "O"],
        )
        scores = _evaluator.calculate_hierarchical_scores(results)
        assert scores["binary"].pii_f == pytest.approx(1.0, abs=1e-6)

    def test_collapses_different_entity_types_to_pii(self):
        """NAME annotation matched by EMAIL_ADDRESS prediction = TP at binary level."""
        results = _make_results(["NAME", "O"], ["EMAIL_ADDRESS", "O"])
        scores = _evaluator.calculate_hierarchical_scores(results)
        assert scores["binary"].pii_recall > 0


# ---------------------------------------------------------------------------
# branch — branch-level (depth-2)
# ---------------------------------------------------------------------------


class TestBranchLevel:
    def test_depth3_maps_to_depth2_ancestor(self):
        """NAME (depth-3, branch PERSON) should map to PERSON at branch level."""
        results = _make_results(["NAME", "O"], ["NAME", "O"])
        scores = _evaluator.calculate_hierarchical_scores(results)
        assert scores["branch"].pii_precision == pytest.approx(1.0, abs=1e-6)

    def test_different_branches_are_different(self):
        """NAME (PERSON branch) vs EMAIL_ADDRESS (CONTACT branch) differ at branch level."""
        results = _make_results(["NAME", "O"], ["EMAIL_ADDRESS", "O"])
        scores = _evaluator.calculate_hierarchical_scores(results)
        person_metrics = scores["branch"].per_type.get("PERSON")
        assert person_metrics is not None
        assert person_metrics.recall == pytest.approx(0.0, abs=1e-6)

    def test_depth2_entity_unchanged(self):
        """PERSON (depth-2) should map to PERSON at branch level unchanged."""
        results = _make_results(["PERSON", "O"], ["PERSON", "O"])
        scores = _evaluator.calculate_hierarchical_scores(results)
        assert scores["branch"].pii_f == pytest.approx(1.0, abs=1e-6)

    def test_mixed_depth_same_branch(self):
        """NAME annotation and PERSON prediction — same PERSON branch at branch level."""
        results = _make_results(["NAME"] * 5, ["PERSON"] * 5)
        scores = _evaluator.calculate_hierarchical_scores(results)
        person_branch = scores["branch"].per_type.get("PERSON")
        assert person_branch is not None
        assert person_branch.recall == pytest.approx(1.0, abs=1e-6)


# ---------------------------------------------------------------------------
# detailed — canonical surface (used as-is from MappedResults)
# ---------------------------------------------------------------------------


class TestDetailedLevel:
    def test_uses_resolved_labels(self):
        """detailed uses the resolved hierarchy node."""
        results = _make_results(["NAME", "O"], ["NAME", "O"])
        scores = _evaluator.calculate_hierarchical_scores(results)
        assert scores["detailed"].pii_f == pytest.approx(1.0, abs=1e-6)

    def test_mismatch_penalised(self):
        """PERSON predicting on NAME annotation creates FP+FN at detailed level."""
        results = _make_results(["NAME", "O"], ["PERSON", "O"])
        scores = _evaluator.calculate_hierarchical_scores(results)
        name_metrics = scores["detailed"].per_type.get("NAME")
        assert name_metrics is not None
        assert name_metrics.recall == pytest.approx(0.0, abs=1e-6)


# ---------------------------------------------------------------------------
# Granularity bonus property
# ---------------------------------------------------------------------------


class TestGranularityBonus:
    @pytest.mark.parametrize(
        ("annotation", "prediction"),
        [
            ("PERSON", "NAME"),
            ("DATE_TIME", "DATE"),
        ],
    )
    @pytest.mark.parametrize("evaluator_type", [SpanEvaluator, TokenEvaluator])
    def test_specific_prediction_scores_tp_at_all_levels(
        self,
        annotation,
        prediction,
        evaluator_type,
    ):
        """A descendant prediction satisfies a less-specific annotation."""
        results = _make_results([annotation, "O"], [prediction, "O"])
        scores = evaluator_type(skip_words=[]).calculate_hierarchical_scores(results)
        for level in ("binary", "branch", "detailed"):
            assert scores[level].pii_f == pytest.approx(1.0, abs=1e-6), (
                f"Expected perfect score at {level}"
            )
        assert scores["detailed"].per_type[annotation].true_positives == 1
        assert scores["detailed"].results[(annotation, annotation)] == 1

    def test_multiple_descendant_spans_combine_for_span_iou(self):
        """Different descendants can jointly cover one broader annotation."""
        results = _make_single_sentence_results(
            ["PERSON", "PERSON"],
            ["NAME", "TITLE"],
        )
        scores = SpanEvaluator(
            skip_words=[],
            iou_threshold=1.0,
            char_based=False,
        ).calculate_hierarchical_scores(results)
        person = scores["detailed"].per_type["PERSON"]
        assert person.true_positives == 1
        assert person.num_predicted == 2
        assert person.false_positives == 0
        assert person.false_negatives == 0

    def test_low_iou_descendants_use_the_projected_type(self):
        """A failed descendant match is attributed to the mapped scoring label."""
        results = _make_single_sentence_results(
            ["PERSON", "PERSON", "PERSON", "PERSON"],
            ["NAME", "O", "NAME", "O"],
        )
        scores = SpanEvaluator(
            skip_words=[],
            iou_threshold=1.0,
            char_based=False,
        ).calculate_hierarchical_scores(results)
        detailed = scores["detailed"]
        # Two NAME spans jointly fail to cover the PERSON annotation: one FN,
        # and each failed span is its own false positive, both attributed to
        # the projected PERSON label rather than to NAME.
        assert detailed.per_type["PERSON"].false_negatives == 1
        assert detailed.per_type["PERSON"].num_predicted == 2
        assert detailed.per_type["PERSON"].false_positives == 2
        assert detailed.results[("O", "PERSON")] == 2
        assert detailed.results[("O", "NAME")] == 0

    def test_custom_hierarchy_is_used_for_descendant_credit(self):
        """Callers can score descendant relationships from a custom taxonomy."""
        hierarchy = EntityHierarchy(
            hierarchy={"PII": {"CUSTOM_PARENT": {"CUSTOM_CHILD": []}}},
            canonical_depth=10,
        )
        df = pd.DataFrame(
            {
                "sentence_id": [0],
                "token": ["value"],
                "annotation": ["CUSTOM_PARENT"],
                "prediction": ["CUSTOM_CHILD"],
                "start_indices": [0],
            }
        )
        mapper = CanonicalMapper(hierarchy=hierarchy)
        mapper.analyze(with_span_ids(df))
        scores = SpanEvaluator(skip_words=[]).calculate_hierarchical_scores(
            mapper.get_mapped_results_dataframe()
        )
        assert scores["detailed"].per_type["CUSTOM_PARENT"].true_positives == 1

    def test_coarse_prediction_scores_tp_at_binary_branch_but_not_detailed(self):
        """Model predicting PERSON (depth-2) on NAME: TP at binary/branch but not detailed."""
        results = _make_results(["NAME", "O"], ["PERSON", "O"])
        scores = _evaluator.calculate_hierarchical_scores(results)
        assert scores["binary"].pii_recall > 0
        person_branch = scores["branch"].per_type.get("PERSON")
        assert person_branch is not None
        assert person_branch.recall == pytest.approx(1.0, abs=1e-6)
        name_detailed = scores["detailed"].per_type.get("NAME")
        assert name_detailed is not None
        assert name_detailed.recall == pytest.approx(0.0, abs=1e-6)

    def test_coarse_generic_prediction_is_not_forgiven_for_tokens(self):
        """Hierarchy scoring must not treat a coarse PII prediction as exact."""
        results = _make_results(["PERSON"], ["PII"])
        direct = TokenEvaluator(skip_words=[]).calculate_score_on_df(results.detailed)
        assert direct.per_type["PERSON"].true_positives == 1

        scores = TokenEvaluator(skip_words=[]).calculate_hierarchical_scores(results)
        person = scores["detailed"].per_type["PERSON"]
        assert person.true_positives == 0
        assert person.false_negatives == 1
        assert scores["detailed"].per_type["PII"].false_positives == 1

    def test_calculate_score_on_df_matches_branch_level(self):
        """calculate_score_on_df(results.branch) == scores['branch']."""
        results = _make_results(
            ["NAME", "EMAIL_ADDRESS", "O"], ["NAME", "EMAIL_ADDRESS", "O"]
        )
        scores = _evaluator.calculate_hierarchical_scores(results)
        direct = _evaluator.calculate_score_on_df(results.branch)
        assert scores["branch"].pii_f == pytest.approx(direct.pii_f, abs=1e-6)


# ---------------------------------------------------------------------------
# Mapping projection scenarios
#
# Hierarchy used (depth):
#   1: PII
#   2: PERSON, LOCATION
#   3: NAME (under PERSON), GPE (under LOCATION)
#   4: FIRST_NAME (under NAME → PERSON)
# ---------------------------------------------------------------------------


class TestMappingProjectionScenarios:
    """End-to-end projection scenarios for get_mapped_results_dataframe().

    Each scenario exercises how annotation and prediction labels at different
    hierarchy depths project across the three evaluation levels (binary /
    branch / detailed) and what effect that has on per-type metrics.
    """

    # ------------------------------------------------------------------
    # Scenario 1: dataset=depth-1 (PII), model=depths 2, 3, 4
    # ------------------------------------------------------------------

    def test_scenario1_binary_is_perfect(self):
        """S1 binary: PII annotation vs PII-collapsed predictions → all TP."""
        results = _make_results(
            ["PII", "PII", "PII"],
            ["PERSON", "NAME", "FIRST_NAME"],
        )
        scores = _evaluator.calculate_hierarchical_scores(results)
        pii_m = scores["binary"].per_type.get("PII")
        assert pii_m is not None
        assert pii_m.recall == pytest.approx(1.0, abs=1e-6)
        assert pii_m.precision == pytest.approx(1.0, abs=1e-6)

    def test_scenario1_branch_credits_descendant_predictions(self):
        """S1 branch: specific predictions satisfy the PII annotation."""
        results = _make_results(
            ["PII", "PII", "PII"],
            ["PERSON", "NAME", "FIRST_NAME"],
        )
        scores = _evaluator.calculate_hierarchical_scores(results)
        pii_m = scores["branch"].per_type.get("PII")
        assert pii_m is not None
        assert pii_m.recall == pytest.approx(1.0, abs=1e-6)
        assert pii_m.precision == pytest.approx(1.0, abs=1e-6)

    def test_scenario1_detailed_credits_descendant_predictions(self):
        """S1 detailed: more-specific predictions satisfy the PII annotation.

        Note: FIRST_NAME resolves to NAME at the default canonical_depth=3, so only
        PERSON and NAME appear as distinct prediction labels before scoring.
        """
        results = _make_results(
            ["PII", "PII", "PII"],
            ["PERSON", "NAME", "FIRST_NAME"],
        )
        scores = _evaluator.calculate_hierarchical_scores(results)
        pii_m = scores["detailed"].per_type.get("PII")
        assert pii_m is not None
        assert pii_m.recall == pytest.approx(1.0, abs=1e-6)
        assert pii_m.precision == pytest.approx(1.0, abs=1e-6)

    # ------------------------------------------------------------------
    # Scenario 2: dataset=depth-3; model=depth-1 (PII)
    # ------------------------------------------------------------------

    def test_scenario2_binary_is_perfect(self):
        """S2 binary: granular annotations collapse to PII, matching PII predictions."""
        results = _make_results(
            ["NAME", "NAME", "NAME"],
            ["PII", "PII", "PII"],
        )
        scores = _evaluator.calculate_hierarchical_scores(results)
        assert scores["binary"].pii_recall == pytest.approx(1.0, abs=1e-6)

    def test_scenario2_branch_person_annotations_miss_pii_predictions(self):
        """S2 branch: NAME becomes PERSON; PII prediction remains too coarse."""
        results = _make_results(
            ["NAME", "NAME", "NAME"],
            ["PII", "PII", "PII"],
        )
        scores = _evaluator.calculate_hierarchical_scores(results)
        person_m = scores["branch"].per_type.get("PERSON")
        assert person_m is not None
        assert person_m.recall == pytest.approx(0.0, abs=1e-6)
        pii_m = scores["branch"].per_type.get("PII")
        assert pii_m is not None
        assert pii_m.false_positives > 0

    def test_scenario2_detailed_annotation_type_misses(self):
        """S2 detailed: NAME gets recall=0 against the coarse PII prediction."""
        results = _make_results(
            ["NAME", "NAME", "NAME"],
            ["PII", "PII", "PII"],
        )
        scores = _evaluator.calculate_hierarchical_scores(results)
        name = scores["detailed"].per_type.get("NAME")
        assert name is not None
        assert name.recall == pytest.approx(0.0, abs=1e-6)

    # ------------------------------------------------------------------
    # Scenario 3: dataset=2×depth-2 + 2×depth-3; model=depth-2 only
    # Annotations: PERSON, LOCATION, NAME, GPE
    # Predictions: PERSON, LOCATION, PERSON, LOCATION
    # ------------------------------------------------------------------

    def test_scenario3_binary_is_perfect(self):
        """S3 binary: all non-O labels collapse to PII on both sides → all TP."""
        results = _make_results(
            ["PERSON", "LOCATION", "NAME", "GPE"],
            ["PERSON", "LOCATION", "PERSON", "LOCATION"],
        )
        scores = _evaluator.calculate_hierarchical_scores(results)
        assert scores["binary"].pii_recall == pytest.approx(1.0, abs=1e-6)
        assert scores["binary"].pii_precision == pytest.approx(1.0, abs=1e-6)

    def test_scenario3_branch_all_tp_because_depth3_maps_to_same_branch(self):
        """S3 branch: NAME→PERSON and GPE→LOCATION, matching depth-2 predictions → all TP."""
        results = _make_results(
            ["PERSON", "LOCATION", "NAME", "GPE"],
            ["PERSON", "LOCATION", "PERSON", "LOCATION"],
        )
        scores = _evaluator.calculate_hierarchical_scores(results)
        person_m = scores["branch"].per_type.get("PERSON")
        location_m = scores["branch"].per_type.get("LOCATION")
        assert person_m is not None
        assert location_m is not None
        assert person_m.recall == pytest.approx(1.0, abs=1e-6)
        assert location_m.recall == pytest.approx(1.0, abs=1e-6)

    def test_scenario3_detailed_depth2_annotations_hit_depth3_annotations_miss(self):
        """S3 detailed: PERSON/LOCATION annotations (depth-2) are TPs; NAME/GPE (depth-3) are FNs."""
        results = _make_results(
            ["PERSON", "LOCATION", "NAME", "GPE"],
            ["PERSON", "LOCATION", "PERSON", "LOCATION"],
        )
        scores = _evaluator.calculate_hierarchical_scores(results)
        # Depth-2 annotations matched by depth-2 predictions → TP
        assert scores["detailed"].per_type["PERSON"].recall == pytest.approx(
            1.0, abs=1e-6
        )
        assert scores["detailed"].per_type["LOCATION"].recall == pytest.approx(
            1.0, abs=1e-6
        )
        # Depth-3 annotations miss because model only predicts at depth-2
        assert scores["detailed"].per_type["NAME"].recall == pytest.approx(
            0.0, abs=1e-6
        )
        assert scores["detailed"].per_type["GPE"].recall == pytest.approx(0.0, abs=1e-6)

    # ------------------------------------------------------------------
    # Scenario 4: dataset=depth-4 (FIRST_NAME), model=depth-2 (PERSON)
    # ------------------------------------------------------------------

    def test_scenario4_binary_is_perfect(self):
        """S4 binary: FIRST_NAME and PERSON both collapse to PII → TP."""
        results = _make_results(["FIRST_NAME"], ["PERSON"])
        scores = _evaluator.calculate_hierarchical_scores(results)
        assert scores["binary"].pii_recall == pytest.approx(1.0, abs=1e-6)
        assert scores["binary"].pii_precision == pytest.approx(1.0, abs=1e-6)

    def test_scenario4_branch_is_tp_because_first_name_maps_to_person(self):
        """S4 branch: FIRST_NAME (depth-4) collapses to PERSON branch; prediction is PERSON → TP."""
        results = _make_results(["FIRST_NAME"], ["PERSON"])
        scores = _evaluator.calculate_hierarchical_scores(results)
        person_m = scores["branch"].per_type.get("PERSON")
        assert person_m is not None
        assert person_m.recall == pytest.approx(1.0, abs=1e-6)
        assert person_m.precision == pytest.approx(1.0, abs=1e-6)

    def test_scenario4_detailed_misses_because_labels_differ(self):
        """S4 detailed: FIRST_NAME annotation (→NAME at canonical_depth=3) vs PERSON prediction.

        FIRST_NAME resolves to NAME, so the annotation entity is NAME at detailed level.
        PERSON prediction does not match NAME → FN for NAME, FP for PERSON.
        """
        results = _make_results(["FIRST_NAME"], ["PERSON"])
        scores = _evaluator.calculate_hierarchical_scores(results)
        # FIRST_NAME resolves to NAME at canonical_depth=3
        name_m = scores["detailed"].per_type.get("NAME")
        assert name_m is not None
        assert name_m.recall == pytest.approx(0.0, abs=1e-6)
        person_m = scores["detailed"].per_type.get("PERSON")
        assert person_m is not None
        assert person_m.false_positives > 0

    # ------------------------------------------------------------------
    # Scenario 5: dataset=depth-2 (PERSON), model=depth-4 (FIRST_NAME)
    # ------------------------------------------------------------------

    def test_scenario5_binary_is_perfect(self):
        """S5 binary: PERSON and FIRST_NAME both collapse to PII → TP."""
        results = _make_results(["PERSON"], ["FIRST_NAME"])
        scores = _evaluator.calculate_hierarchical_scores(results)
        assert scores["binary"].pii_recall == pytest.approx(1.0, abs=1e-6)
        assert scores["binary"].pii_precision == pytest.approx(1.0, abs=1e-6)

    def test_scenario5_branch_is_tp_because_first_name_collapses_to_person(self):
        """S5 branch: FIRST_NAME prediction collapses to PERSON; annotation is PERSON → TP."""
        results = _make_results(["PERSON"], ["FIRST_NAME"])
        scores = _evaluator.calculate_hierarchical_scores(results)
        person_m = scores["branch"].per_type.get("PERSON")
        assert person_m is not None
        assert person_m.recall == pytest.approx(1.0, abs=1e-6)
        assert person_m.precision == pytest.approx(1.0, abs=1e-6)

    def test_scenario5_detailed_credits_more_specific_prediction(self):
        """S5 detailed: PERSON annotation vs FIRST_NAME prediction (→NAME at canonical_depth=3).

        FIRST_NAME resolves to NAME, so the prediction entity is NAME at detailed level.
        NAME is a descendant of PERSON, so the prediction receives full credit.
        """
        results = _make_results(["PERSON"], ["FIRST_NAME"])
        scores = _evaluator.calculate_hierarchical_scores(results)
        person_m = scores["detailed"].per_type.get("PERSON")
        assert person_m is not None
        assert person_m.recall == pytest.approx(1.0, abs=1e-6)
        assert person_m.precision == pytest.approx(1.0, abs=1e-6)


# ---------------------------------------------------------------------------
# Confusion matrix consistency with per_type metrics (multiple overlaps)
# ---------------------------------------------------------------------------


class TestConfusionMatrixConsistency:
    """The `results` confusion matrix must agree with per_type TP/FN counts
    when one annotation overlaps predictions of several types."""

    _overlap_evaluator = SpanEvaluator(
        skip_words=[], iou_threshold=0.5, char_based=False
    )

    def test_tp_annotation_has_no_missed_cell(self):
        """A high-IoU same-branch match plus a low-IoU different-type overlap:
        the TP annotation must not also produce an (ann_type, 'O') cell."""
        results = _make_single_sentence_results(
            ["PERSON", "PERSON", "PERSON"],
            ["NAME", "TITLE", "LOCATION"],
        )
        scores = self._overlap_evaluator.calculate_hierarchical_scores(results)
        branch = scores["branch"]
        person_m = branch.per_type["PERSON"]
        assert person_m.true_positives == 1
        assert person_m.false_negatives == 0
        assert branch.results[("PERSON", "PERSON")] == 1
        assert branch.results.get(("PERSON", "O"), 0) == 0
        # The low-IoU LOCATION overlap is only a spurious prediction
        assert branch.results.get(("O", "LOCATION"), 0) == 1

    def test_fn_annotation_missed_cell_counted_once(self):
        """An annotation overlapping several low-IoU prediction types is one FN
        and must contribute exactly one (ann_type, 'O') cell."""
        results = _make_single_sentence_results(
            ["PERSON", "PERSON", "PERSON"],
            ["LOCATION", "DATE_TIME", "ORGANIZATION"],
        )
        scores = self._overlap_evaluator.calculate_hierarchical_scores(results)
        detailed = scores["detailed"]
        person_m = detailed.per_type["PERSON"]
        assert person_m.false_negatives == 1
        assert detailed.results.get(("PERSON", "O"), 0) == 1

    def test_tp_annotation_has_no_wrong_entity_cell(self):
        """A same-type high-IoU match plus a different-type high-IoU overlap:
        the TP annotation's row must not also gain a wrong-entity cell."""
        results = _make_single_sentence_results(
            ["PERSON", "PERSON", "PERSON", "PERSON"],
            ["LOCATION", "LOCATION", "PERSON", "PERSON"],
        )
        scores = self._overlap_evaluator.calculate_hierarchical_scores(results)
        branch = scores["branch"]
        person_m = branch.per_type["PERSON"]
        assert person_m.true_positives == 1
        assert person_m.false_negatives == 0
        assert branch.results[("PERSON", "PERSON")] == 1
        assert branch.results.get(("PERSON", "LOCATION"), 0) == 0
        # The different-type predictions are only a spurious prediction
        assert branch.results.get(("O", "LOCATION"), 0) == 1


# ---------------------------------------------------------------------------
# Neighbouring prediction fragments at each level
# ---------------------------------------------------------------------------


class TestFragmentedPredictions:
    """Neighbouring fragments jointly cover a gold span only at the levels
    where they share a type."""

    @pytest.mark.parametrize(
        ("gold_label", "fragment_labels", "expected"),
        [
            (
                "PERSON",
                ["PERSON", "PERSON"],
                {
                    "binary": {"PII": (1, 0, 0)},
                    "branch": {"PERSON": (1, 0, 0)},
                    "detailed": {"PERSON": (1, 0, 0)},
                },
            ),
            (
                "PERSON",
                ["PERSON", "LOCATION"],
                {
                    "binary": {"PII": (1, 0, 0)},
                    "branch": {"PERSON": (0, 1, 1), "LOCATION": (0, 0, 1)},
                    "detailed": {"PERSON": (0, 1, 1), "LOCATION": (0, 0, 1)},
                },
            ),
            # Same branch, different detailed types: only detailed splits them.
            (
                "NAME",
                ["NAME", "USERNAME"],
                {
                    "binary": {"PII": (1, 0, 0)},
                    "branch": {"PERSON": (1, 0, 0)},
                    "detailed": {"NAME": (0, 1, 1), "USERNAME": (0, 0, 1)},
                },
            ),
            # Both fragments project to the gold NAME at the detailed level.
            (
                "NAME",
                ["FIRST_NAME", "LAST_NAME"],
                {
                    "binary": {"PII": (1, 0, 0)},
                    "branch": {"PERSON": (1, 0, 0)},
                    "detailed": {"NAME": (1, 0, 0)},
                },
            ),
        ],
        ids=["same-type", "different-branch", "same-branch", "projected-to-gold"],
    )
    def test_li_na_fragments(self, gold_label, fragment_labels, expected):
        df = make_results_df(
            ["I", "met", "Li", "Na", "today"],
            ["O", "O", gold_label, gold_label, "O"],
            ["O", "O", *fragment_labels, "O"],
        )
        df[PREDICTION_SPAN_ID] = [None, None, 0, 1, None]
        mapper = CanonicalMapper()
        mapper.analyze(df)
        scores = SpanEvaluator(skip_words=[]).calculate_hierarchical_scores(
            mapper.get_mapped_results_dataframe()
        )
        for level, expected_counts in expected.items():
            counts = {
                entity_type: (m.true_positives, m.false_negatives, m.false_positives)
                for entity_type, m in scores[level].per_type.items()
            }
            assert counts == expected_counts, level
