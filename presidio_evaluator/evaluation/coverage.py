"""Character-level coverage metrics: leakage and excess.

Typed span scores (e.g. ``SpanEvaluator`` IoU F1) are symmetric: a
character of gold PII left uncovered and a character of non-PII wrongly
flagged cost the same. For a de-identification system the risks are not
symmetric — uncovered gold PII leaks, while over-flagging costs utility.

``calculate_coverage`` measures the two directions separately, at
character level and regardless of entity type:

- **leakage**: gold PII characters not covered by any prediction,
  divided by total gold PII characters.
- **excess**: predicted characters that are not gold PII, divided by
  total predicted characters.

Coverage complements typed span scoring; it does not replace it. A
prediction with the wrong entity type still covers its characters, so
leakage is blind to type errors, and a change can be leakage-neutral
while improving typed correctness (or the reverse). Report all three
axes — leakage, excess, typed span score — when comparing systems or
gating a recognizer change against a baseline.
"""

from dataclasses import dataclass
from typing import TYPE_CHECKING, Union

if TYPE_CHECKING:
    from presidio_evaluator.data_objects import InputSample, Span

# A sample is either an InputSample (gold or predicted spans in .spans)
# or a plain list of Span objects.
SampleLike = Union["InputSample", list["Span"]]


@dataclass(frozen=True)
class CoverageResult:
    """Character-level leakage/excess over a set of samples."""

    leakage: float
    """Fraction of gold PII characters not covered by any prediction."""

    excess: float
    """Fraction of predicted characters that are not gold PII."""

    gold_characters: int
    predicted_characters: int
    leaked_characters: int
    excess_characters: int

    @property
    def character_recall(self) -> float:
        """Fraction of gold PII characters covered by a prediction."""
        return 1.0 - self.leakage

    @property
    def character_precision(self) -> float:
        """Fraction of predicted characters that are gold PII."""
        return 1.0 - self.excess


def _spans_of(sample: SampleLike) -> list["Span"]:
    spans = getattr(sample, "spans", sample)
    return list(spans)


def _covered_characters(spans: list["Span"]) -> set[int]:
    characters: set[int] = set()
    for span in spans:
        characters.update(range(span.start_position, span.end_position))
    return characters


def calculate_coverage(
    gold_samples: list[SampleLike],
    predicted_samples: list[SampleLike],
) -> CoverageResult:
    """Calculate character-level leakage and excess.

    :param gold_samples: Gold samples, aligned by index with
        ``predicted_samples``. Each item is an ``InputSample`` (spans in
        ``.spans``) or a list of gold ``Span`` objects.
    :param predicted_samples: Predicted samples in the same format and
        order. Overlapping predictions are unioned, so a character
        covered by several predictions counts once.
    :return: A ``CoverageResult`` aggregated (micro) over all samples.
        ``leakage`` is 0.0 when there are no gold characters and
        ``excess`` is 0.0 when there are no predicted characters.
    :raises ValueError: If the two sample lists differ in length.
    """
    if len(gold_samples) != len(predicted_samples):
        raise ValueError(
            "gold_samples and predicted_samples must have the same length "
            f"({len(gold_samples)} != {len(predicted_samples)})"
        )

    gold_characters = 0
    predicted_characters = 0
    leaked_characters = 0
    excess_characters = 0

    for gold_sample, predicted_sample in zip(
        gold_samples, predicted_samples, strict=True
    ):
        gold = _covered_characters(_spans_of(gold_sample))
        predicted = _covered_characters(_spans_of(predicted_sample))
        gold_characters += len(gold)
        predicted_characters += len(predicted)
        leaked_characters += len(gold - predicted)
        excess_characters += len(predicted - gold)

    return CoverageResult(
        leakage=leaked_characters / gold_characters if gold_characters else 0.0,
        excess=excess_characters / predicted_characters
        if predicted_characters
        else 0.0,
        gold_characters=gold_characters,
        predicted_characters=predicted_characters,
        leaked_characters=leaked_characters,
        excess_characters=excess_characters,
    )
