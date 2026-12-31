"""Character-level evaluation of PII detection results.

The third evaluation level, next to :class:`TokenEvaluator` (per token)
and :class:`SpanEvaluator` (per span): predictions and annotations are
compared per character, using the exact character offsets of the gold and
predicted spans (the ``annotation_start``/``annotation_end`` and
``prediction_start``/``prediction_end`` columns ``predict_dataset``
carries in the results DataFrame). A prediction covering part of a token
covers only those characters: predicting ``example.com`` for the gold
``john.smith@example.com`` covers 11 of 22 characters, so the local part
counts as leaked. Whitespace inside a span counts as part of the span;
characters outside every span are not counted.

Binary (PII vs ``"O"``) character recall and precision are the
coverage questions an anonymization pipeline asks:

- **leakage** = ``1 - pii_recall``: gold PII characters no prediction
  covers. Leaked characters survive anonymization.
- **excess** = ``1 - pii_precision``: predicted characters outside
  gold PII. Excess characters are over-redaction.

Per-type precision/recall apply the same counting within each entity
type, so a wrong-type prediction is a false positive for the predicted
type and a false negative for the annotated type, while still covering
its characters in the binary score. All counts in the returned
:class:`EvaluationResult` (``pii_predicted``, ``per_type`` counts,
``results``) are character counts, not token or span counts.

Why a miss and an over-flag should not weigh the same, and when to
report this level next to token/span scores, is covered in
``docs/character_evaluation.md``.
"""

from collections import Counter, defaultdict
from typing import Literal

import pandas as pd

from presidio_evaluator.entity_mapping.data_objects import (
    ANNOTATION_END,
    ANNOTATION_SPAN_ID,
    ANNOTATION_START,
    PREDICTION_END,
    PREDICTION_SPAN_ID,
    PREDICTION_START,
)
from presidio_evaluator.evaluation import (
    BaseEvaluator,
    DeprecationError,
    ErrorType,
    EvaluationResult,
    ModelError,
)
from presidio_evaluator.evaluation.evaluation_result import PIIEvaluationMetrics
from presidio_evaluator.models import BaseModel
from presidio_evaluator.span_to_tag import split_scheme_prefix

REQUIRED_COLUMNS = (
    "sentence_id",
    "token",
    "annotation",
    "prediction",
    "start_indices",
    ANNOTATION_START,
    ANNOTATION_END,
    PREDICTION_START,
    PREDICTION_END,
)

# Label column -> (span-id column, start column, end column). The span-id
# column is optional; offsets are not, since without them coverage would
# silently fall back to whole labelled tokens.
_SIDES = {
    "annotation": (ANNOTATION_SPAN_ID, ANNOTATION_START, ANNOTATION_END),
    "prediction": (PREDICTION_SPAN_ID, PREDICTION_START, PREDICTION_END),
}


class CharacterEvaluator(BaseEvaluator):
    """Evaluate PII detection per character, binary and per entity type.

    Same interface as :class:`TokenEvaluator` and :class:`SpanEvaluator`:
    build a results DataFrame with ``model.predict_dataset()`` (and
    optionally ``CanonicalMapper``), then call
    :meth:`calculate_score_on_df`. Coverage is computed from the span
    character offsets in the DataFrame, so partial-token predictions
    score partial coverage.

    There are no ``generic_entities``/``skip_words`` parameters: types are
    compared exactly and every character of a span counts, so neither
    setting could change a score here.
    """

    def __init__(
        self,
        verbose: bool = False,
        model: BaseModel | None = None,
        entities_to_keep: list[str] | None = None,
    ) -> None:
        """
        Initialize the CharacterEvaluator.

        :param model: Deprecated, must be None (see BaseEvaluator).
        :param verbose: Whether to print debug information.
        :param entities_to_keep: Entity types to score; spans of any
            other type are ignored on both sides.
        """
        super().__init__(
            model=model,
            verbose=verbose,
            entities_to_keep=entities_to_keep,
            skip_words=[],
        )

    def calculate_score(
        self,
        evaluation_results: list[EvaluationResult],
        entities: list[str] | None = None,
        beta: float = 2.0,
    ) -> EvaluationResult:
        raise DeprecationError(
            "calculate_score() has been removed. Use calculate_score_on_df() instead:\n"
            "  result = evaluator.calculate_score_on_df(results_df=mapped_df)\n"
            "See notebooks/4_Evaluate_Presidio_Analyzer.ipynb for a full example.",
        )

    def calculate_score_on_df(
        self,
        results_df: pd.DataFrame,
        beta: float = 2,
        level: Literal["entity", "pii", "both"] = "both",
        evaluation_result: EvaluationResult | None = None,
    ) -> EvaluationResult:
        """Score a results DataFrame per character.

        :param results_df: DataFrame as produced by
            ``model.predict_dataset()`` and optionally processed by
            ``CanonicalMapper.get_mapped_results_dataframe()``, carrying
            the span offset columns ``annotation_start``/
            ``annotation_end``/``prediction_start``/``prediction_end``
            (exact ``[start, end)`` character offsets of the span
            segment labelling each token, None for ``O`` tokens).
        :param beta: F-beta parameter (default 2).
        :param level: ``"entity"`` for per-type metrics only, ``"pii"``
            for binary PII-vs-``"O"`` metrics only, ``"both"`` (default)
            for both.
        :param evaluation_result: Optional existing EvaluationResult to
            accumulate into. Character counts are added to its counters;
            the precision/recall fields are recomputed from the totals
            for the levels requested.
        :return: EvaluationResult with character-level metrics. Binary
            leakage is ``1 - pii_recall`` and binary excess is
            ``1 - pii_precision``. Precision/recall are NaN when their
            denominator (predicted/annotated characters) is zero, as in
            the other evaluators. ``model_errors`` are token-level, for
            the plotting/error-analysis code.
        :raises ValueError: If a required column is missing, or a
            labelled token carries no span offsets.
        """
        missing = [c for c in REQUIRED_COLUMNS if c not in results_df.columns]
        if missing:
            raise ValueError(
                f"results_df is missing columns {missing}. Character "
                "evaluation needs the span character offsets "
                "model.predict_dataset() writes; rebuild the DataFrame "
                "with it (CanonicalMapper passes the offset columns "
                "through every level)."
            )

        if evaluation_result is None:
            evaluation_result = EvaluationResult()

        # (annotation, prediction) -> character count, plus per-token
        # errors for the plotting/error-analysis code.
        char_counts: Counter = Counter()
        for sentence_id, sentence_df in results_df.groupby("sentence_id", sort=False):
            char_counts.update(self._count_sentence(sentence_df))
            evaluation_result.model_errors.extend(
                self._sentence_errors(sentence_id, sentence_df)
            )

        evaluation_result.results.update(char_counts)

        if level in ("entity", "both"):
            self._update_per_type(evaluation_result, beta)
        if level in ("pii", "both"):
            self._update_binary(evaluation_result, beta)
        return evaluation_result

    def _label(self, label: str) -> str:
        _, entity_type = split_scheme_prefix(str(label))
        if entity_type == "O":
            return "O"
        if self.entities_to_keep and entity_type not in self.entities_to_keep:
            return "O"
        return entity_type

    def _segments(
        self, sentence_df: pd.DataFrame, side: str
    ) -> list[tuple[int, int, str]]:
        """Deduplicated ``(start, end, label)`` span segments of one side.

        The offset columns repeat a segment on every token row it labels,
        so rows are deduplicated by span id + offsets + label (by offsets
        + label when the span-id column is absent). Rows whose label is
        ``"O"`` — including types suppressed by the mapper or filtered by
        ``entities_to_keep`` — contribute no segment.
        """
        id_column, start_column, end_column = _SIDES[side]
        span_ids = (
            sentence_df[id_column]
            if id_column in sentence_df.columns
            else [None] * len(sentence_df)
        )
        segments: dict[tuple, tuple[int, int, str]] = {}
        rows = zip(
            sentence_df[side],
            span_ids,
            sentence_df[start_column],
            sentence_df[end_column],
            strict=True,
        )
        for raw_label, span_id, raw_start, raw_end in rows:
            label = self._label(raw_label)
            if label == "O":
                continue
            start = self._offset(raw_start, side, start_column)
            end = self._offset(raw_end, side, end_column)
            if end <= start:
                raise ValueError(
                    f"{side} span offsets [{start}, {end}) are empty or "
                    "reversed; offsets must be [start, end) character "
                    "positions as written by model.predict_dataset()."
                )
            key_id = (
                None
                if span_id is not None
                and not isinstance(span_id, str)
                and pd.isna(span_id)
                else span_id
            )
            key = (key_id, start, end, label)
            segments.setdefault(key, (start, end, label))
        return list(segments.values())

    @staticmethod
    def _offset(value, side: str, column: str) -> int:
        if value is None or (not isinstance(value, str) and pd.isna(value)):
            raise ValueError(
                f"A token labelled {side} carries no {column} offset. "
                "Character evaluation counts exact span coverage, so "
                "every labelled token needs its span offsets; rebuild "
                "the DataFrame with model.predict_dataset()."
            )
        offset = int(value)
        if offset != value:
            raise ValueError(f"{column} offset {value!r} is not an integer position.")
        return offset

    def _count_sentence(self, sentence_df: pd.DataFrame) -> Counter:
        """Count characters by (annotation, prediction) for one sentence.

        Characters are keyed by position, so overlapping spans cannot
        double-count a character. Only characters inside a gold or
        predicted span are counted; whitespace inside a span counts,
        whitespace outside every span does not.
        """
        annotation_by_char: dict[int, str] = {}
        for start, end, label in self._segments(sentence_df, "annotation"):
            for position in range(start, end):
                annotation_by_char[position] = label
        prediction_by_char: dict[int, str] = {}
        for start, end, label in self._segments(sentence_df, "prediction"):
            for position in range(start, end):
                prediction_by_char[position] = label
        counts: Counter = Counter()
        for position in annotation_by_char.keys() | prediction_by_char.keys():
            counts[
                (
                    annotation_by_char.get(position, "O"),
                    prediction_by_char.get(position, "O"),
                )
            ] += 1
        return counts

    def _sentence_errors(
        self, sentence_id, sentence_df: pd.DataFrame
    ) -> list[ModelError]:
        errors = []
        rows = zip(
            sentence_df["token"],
            sentence_df["start_indices"],
            sentence_df["annotation"],
            sentence_df["prediction"],
            strict=True,
        )
        for token, start, raw_annotation, raw_prediction in rows:
            annotation = self._label(raw_annotation)
            prediction = self._label(raw_prediction)
            if annotation == prediction:
                continue
            if annotation == "O":
                error_type = ErrorType.FP
            elif prediction == "O":
                error_type = ErrorType.FN
            else:
                error_type = ErrorType.WrongEntity
            errors.append(
                ModelError(
                    error_type=error_type,
                    annotation=annotation,
                    prediction=prediction,
                    token=token,
                    sample_id=sentence_id,
                    start=start,
                    end=start + len(token),
                )
            )
        return errors

    @staticmethod
    def _metrics(
        true_positives: int,
        false_positives: int,
        false_negatives: int,
        beta: float,
    ) -> PIIEvaluationMetrics:
        num_predicted = true_positives + false_positives
        num_annotated = true_positives + false_negatives
        precision = CharacterEvaluator.precision(
            tp=true_positives, num_predicted=num_predicted
        )
        recall = CharacterEvaluator.recall(
            tp=true_positives, num_annotated=num_annotated
        )
        return PIIEvaluationMetrics(
            precision=precision,
            recall=recall,
            f_beta=CharacterEvaluator.f_beta(precision, recall, beta),
            num_predicted=num_predicted,
            num_annotated=num_annotated,
            true_positives=true_positives,
            false_positives=false_positives,
            false_negatives=false_negatives,
        )

    def _update_per_type(self, result: EvaluationResult, beta: float) -> None:
        counts: dict[str, list[int]] = defaultdict(lambda: [0, 0, 0])  # tp, fp, fn
        for (annotation, prediction), chars in result.results.items():
            if annotation == prediction:
                if annotation != "O":
                    counts[annotation][0] += chars
                continue
            if prediction != "O":
                counts[prediction][1] += chars
            if annotation != "O":
                counts[annotation][2] += chars
        result.per_type = {
            entity: self._metrics(tp, fp, fn, beta)
            for entity, (tp, fp, fn) in counts.items()
        }
        result.n = sum(m.num_annotated for m in result.per_type.values())

    def _update_binary(self, result: EvaluationResult, beta: float) -> None:
        tp = fp = fn = 0
        for (annotation, prediction), chars in result.results.items():
            if annotation != "O" and prediction != "O":
                tp += chars
            elif prediction != "O":
                fp += chars
            elif annotation != "O":
                fn += chars
        metrics = self._metrics(tp, fp, fn, beta)
        result.pii_precision = metrics.precision
        result.pii_recall = metrics.recall
        result.pii_f = metrics.f_beta
        result.pii_predicted = metrics.num_predicted
        result.pii_annotated = metrics.num_annotated
        result.pii_true_positives = tp
        result.pii_false_positives = fp
        result.pii_false_negatives = fn
