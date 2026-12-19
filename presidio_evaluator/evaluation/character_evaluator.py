"""Character-level evaluation of PII detection results.

The third evaluation level, next to :class:`TokenEvaluator` (per token)
and :class:`SpanEvaluator` (per span): predictions and annotations are
compared per character. A character counts as covered when it falls
inside a token labelled with an entity type; the token's character
range is ``start_indices[i] .. start_indices[i] + len(token)``.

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

from presidio_evaluator.evaluation import (
    BaseEvaluator,
    DeprecationError,
    ErrorType,
    EvaluationResult,
    ModelError,
)
from presidio_evaluator.evaluation.evaluation_result import PIIEvaluationMetrics
from presidio_evaluator.models import BaseModel

REQUIRED_COLUMNS = ("sentence_id", "token", "annotation", "prediction", "start_indices")


class CharacterEvaluator(BaseEvaluator):
    """Evaluate PII detection per character, binary and per entity type.

    Same interface as :class:`TokenEvaluator` and :class:`SpanEvaluator`:
    build a results DataFrame with ``model.predict_dataset()`` (and
    optionally ``CanonicalMapper``), then call
    :meth:`calculate_score_on_df`. No span reconstruction is needed, so
    the span-id columns are not required.
    """

    def __init__(
        self,
        verbose: bool = False,
        model: BaseModel | None = None,
        entities_to_keep: list[str] | None = None,
        generic_entities: list[str] | None = None,
        skip_words: list | None = None,
    ) -> None:
        """
        Initialize the CharacterEvaluator.

        :param model: Deprecated, must be None (see BaseEvaluator).
        :param verbose: Whether to print debug information.
        :param entities_to_keep: Entity types to score; characters of
            any other type count as ``"O"`` on both sides.
        :param generic_entities: Accepted for interface parity with the
            other evaluators; character counting compares types exactly,
            so it has no effect here.
        :param skip_words: Accepted for interface parity; every
            character of a labelled token counts, so it has no effect
            here. Pass ``[]`` to silence the default-skip-words warning.
        """
        super().__init__(
            model=model,
            verbose=verbose,
            entities_to_keep=entities_to_keep,
            generic_entities=generic_entities,
            skip_words=skip_words,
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
        allow_generic_entities: bool = True,
        **kwargs,
    ) -> EvaluationResult:
        """Score a results DataFrame per character.

        :param results_df: DataFrame with columns ``sentence_id``,
            ``token``, ``annotation``, ``prediction`` and
            ``start_indices``, as produced by ``model.predict_dataset()``
            and optionally processed by
            ``CanonicalMapper.get_mapped_results_dataframe()``.
        :param beta: F-beta parameter (default 2).
        :param level: ``"entity"`` for per-type metrics only, ``"pii"``
            for binary PII-vs-``"O"`` metrics only, ``"both"`` (default)
            for both.
        :param evaluation_result: Optional existing EvaluationResult to
            accumulate into. Character counts are added to its counters;
            the precision/recall fields are recomputed from the totals
            for the levels requested.
        :param allow_generic_entities: Accepted for signature
            compatibility with the other evaluators; no effect here.
        :return: EvaluationResult with character-level metrics. Binary
            leakage is ``1 - pii_recall`` and binary excess is
            ``1 - pii_precision``. Precision/recall are NaN when their
            denominator (predicted/annotated characters) is zero, as in
            the other evaluators.
        :raises ValueError: If a required column is missing.
        """
        missing = [c for c in REQUIRED_COLUMNS if c not in results_df.columns]
        if missing:
            raise ValueError(
                f"results_df is missing columns {missing}. Build it with "
                "model.predict_dataset(), or pass it through "
                "CanonicalMapper.get_mapped_results_dataframe()."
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
        if label == "O":
            return "O"
        if self.entities_to_keep and label not in self.entities_to_keep:
            return "O"
        return label

    def _count_sentence(self, sentence_df: pd.DataFrame) -> Counter:
        """Count characters by (annotation, prediction) for one sentence.

        Characters are keyed by position, so overlapping tokens cannot
        double-count a character. Whitespace between tokens belongs to
        no token and is not counted.
        """
        annotation_by_char: dict[int, str] = {}
        prediction_by_char: dict[int, str] = {}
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
            for position in range(start, start + len(token)):
                annotation_by_char[position] = annotation
                prediction_by_char[position] = prediction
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
