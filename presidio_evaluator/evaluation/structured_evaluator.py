"""Column-level evaluation for structured PII detection (ADR-004).

The unit of evaluation is one table column (or JSON key path), matching how
``presidio-structured`` predicts (one entity type per column) and how
``StructuredEngine`` acts (it anonymizes only the columns in
``entity_mapping``). A missed column is therefore left in the clear in full,
while a wrongly typed column is still anonymized, only with a different
operator. The binary level answers "was every PII column flagged?"; the
branch and detailed levels answer "was the type right?".

This module never imports ``presidio-structured``: the adapter reads only
``analysis.entity_mapping``, and a plain ``dict[str, str]`` from any other
structured detector works the same way.
"""

from collections.abc import Mapping
from typing import Literal, Protocol

import pandas as pd

from presidio_evaluator.evaluation import EvaluationResult
from presidio_evaluator.evaluation.token_evaluator import TokenEvaluator

NON_PII_LABEL = "NON_PII"
NO_ENTITY = "O"

RESULTS_COLUMNS = ["table_id", "column", "annotation", "prediction"]


class StructuredAnalysisLike(Protocol):
    """Anything with an ``entity_mapping`` of column name to entity type."""

    entity_mapping: Mapping[str, str]


def _normalize(label: str) -> str:
    """Map the structured ``NON_PII`` label to the evaluator's ``O``.

    The label has to be ``O``, not ``NON_PII``: ``CanonicalMapper`` resolves
    the string ``NON_PII`` to ``PII``, which would turn every non-PII column
    into a hit.
    """
    return NO_ENTITY if label == NON_PII_LABEL else label


def structured_analysis_to_results_df(
    analysis: StructuredAnalysisLike | Mapping[str, str],
    ground_truth: Mapping[str, str],
    table_id: str,
) -> pd.DataFrame:
    """Build the column results DataFrame for one table or JSON document.

    One row per ground-truth column, with columns ``table_id``, ``column``,
    ``annotation`` and ``prediction``. A column absent from the prediction
    mapping, or mapped to ``NON_PII``, becomes ``O`` — this gives the Pandas
    builder (which drops ``NON_PII`` columns) and the JSON builder (which
    never emits it) the same rule. Ground-truth ``NON_PII`` also becomes
    ``O``.

    :param analysis: A ``StructuredAnalysis`` (anything with an
        ``entity_mapping`` attribute) or a plain ``dict[str, str]`` mapping
        column names (or JSON dot paths) to predicted entity types.
    :param ground_truth: Mapping of column name (or JSON dot path) to the
        true entity type, or ``NON_PII`` / ``O`` for a non-PII column.
    :param table_id: Identifier of the table or JSON document, carried
        through so tables that share column names stay separate.
    :return: DataFrame with one row per ground-truth column, in
        ground-truth order.
    :raises ValueError: If the prediction mapping contains a column that is
        missing from the ground truth, so a false positive cannot fall out
        of the score unnoticed.
    """
    entity_mapping: Mapping[str, str] = (
        analysis if isinstance(analysis, Mapping) else analysis.entity_mapping
    )

    unknown = [column for column in entity_mapping if column not in ground_truth]
    if unknown:
        raise ValueError(
            f"Predicted column(s) {unknown} for table {table_id!r} are missing "
            "from the ground truth. Add them to the ground truth (as NON_PII "
            "if they are not PII) so they are scored instead of ignored."
        )

    return pd.DataFrame(
        {
            "table_id": [table_id] * len(ground_truth),
            "column": list(ground_truth),
            "annotation": [_normalize(label) for label in ground_truth.values()],
            "prediction": [
                _normalize(entity_mapping.get(column, NO_ENTITY))
                for column in ground_truth
            ],
        },
        columns=RESULTS_COLUMNS,
    )


class StructuredEvaluator(TokenEvaluator):
    """Evaluate PII column identification, one column at a time.

    Subclasses :class:`TokenEvaluator`, which already counts one
    ``(annotation, prediction)`` pair per row — per-column counting once each
    row is a column. The subclass only turns the 4-column frame from
    :func:`structured_analysis_to_results_df` into the token schema
    (``table_id`` → ``sentence_id``, ``column`` → ``token``, column position
    → ``start_indices``) and defaults ``skip_words`` to ``[]``: column names
    are not tokens, and ``name``, ``age``, ``address``, ``street``, ``city``,
    ``state``, ``zip``, ``country``, ``year``, ``month`` and ``day`` are all
    default skip words, so keeping the defaults would silently skip errors
    on exactly the columns that matter.

    Works with the existing pipeline unchanged: pass the results frame
    through ``CanonicalMapper`` and call
    :meth:`calculate_hierarchical_scores` for binary / branch / detailed
    scores, or score a single frame directly with
    :meth:`calculate_score_on_df`. ``model_errors`` holds the column name in
    ``token``, so error analysis reads ``phone: PHONE_NUMBER → PERSON``.
    """

    def __init__(
        self,
        verbose: bool = False,
        entities_to_keep: list[str] | None = None,
        generic_entities: list[str] | None = None,
        skip_words: list | None = None,
    ) -> None:
        """
        :param verbose: Whether to print debug information.
        :param entities_to_keep: List of entity names to focus the evaluator
            on (and ignore the rest). Default is None = all entities.
        :param generic_entities: List of entities that are not considered an
            error if detected instead of some other entity.
        :param skip_words: Words to skip. Defaults to ``[]`` — column names
            must never be skipped. Pass a list only to deliberately exclude
            columns by name.
        """
        super().__init__(
            verbose=verbose,
            entities_to_keep=entities_to_keep,
            generic_entities=generic_entities,
            skip_words=[] if skip_words is None else skip_words,
        )

    def calculate_score_on_df(
        self,
        results_df: pd.DataFrame,
        beta: float = 2.0,
        level: Literal["entity", "pii", "both"] = "both",
        allow_generic_entities: bool = True,
        **kwargs,
    ) -> EvaluationResult:
        """Score a column results DataFrame, one row per column.

        Accepts the 4-column schema from
        :func:`structured_analysis_to_results_df` (``table_id``, ``column``,
        ``annotation``, ``prediction``), optionally processed by
        ``CanonicalMapper.get_mapped_results_dataframe()``, which carries the
        extra columns through each level. A frame already in the token
        schema (``sentence_id``, ``token``, …) is passed through unchanged.

        :param results_df: Column results DataFrame.
        :param beta: F-beta parameter for score calculation (default 2.0;
            recall matters more, since a missed column ships unanonymized).
        :param level: Which metrics to compute. One of ``"entity"``,
            ``"pii"``, or ``"both"`` (default).
        :param allow_generic_entities: Whether generic labels such as
            ``PII`` may satisfy a more-specific annotation. Hierarchical
            scoring disables this because granularity projection is handled
            by ``CanonicalMapper``.
        :return: EvaluationResult with per-type and binary (``pii_*``)
            precision/recall/F-beta, all counts in columns.
        """
        if "column" in results_df.columns:
            results_df = self._to_token_schema(results_df)
        return super().calculate_score_on_df(
            results_df,
            beta=beta,
            level=level,
            allow_generic_entities=allow_generic_entities,
            **kwargs,
        )

    @staticmethod
    def _to_token_schema(results_df: pd.DataFrame) -> pd.DataFrame:
        """Rename the column schema to the token schema TokenEvaluator reads."""
        token_df = results_df.rename(
            columns={"table_id": "sentence_id", "column": "token"}
        ).copy()
        # Column position within its table, so model errors keep a stable
        # ordering and start index per column.
        token_df["start_indices"] = token_df.groupby(
            "sentence_id", sort=False
        ).cumcount()
        return token_df
