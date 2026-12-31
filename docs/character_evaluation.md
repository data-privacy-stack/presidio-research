# Character Evaluation in Presidio Evaluator

Character evaluation is the third evaluation level, next to
[token evaluation](token_evaluation.md) and
[span evaluation](span_evaluation.md). Predictions and annotations are
compared per character, using the exact character offsets of the gold and
predicted spans — not the tokens they label. A prediction covering part of
a token covers only those characters: predicting `example.com` for the
gold `john.smith@example.com` covers 11 of 22 characters, and the local
part counts as leaked. Likewise `212-555` covers 7 of the 12 characters
of `212-555-1234`, and `Maria Garcia` covers 12 of the 18 characters of
`Maria Garcia-Lopez`.

The offsets travel in the results DataFrame: `model.predict_dataset()`
writes `annotation_start`/`annotation_end` and
`prediction_start`/`prediction_end` columns with the `[start, end)`
character offsets of the span segment labelling each token (`None` for
`O` tokens), after the same overlap resolution that produces the token
labels. `CanonicalMapper` passes them through every level untouched, so
hierarchical character scores work like the other evaluators'.
`CharacterEvaluator` raises if the offset columns are missing rather than
falling back to whole-token coverage.

```python
from presidio_evaluator.evaluation import CharacterEvaluator

evaluator = CharacterEvaluator()
result = evaluator.calculate_score_on_df(mapped_results.branch, beta=2)
leakage = 1 - result.pii_recall
excess = 1 - result.pii_precision
```

Notebook 4 reports leakage and excess next to the token and span scores.

## Binary and per-type scores

Like the other evaluators, `calculate_score_on_df` returns an
`EvaluationResult` and takes a `level` parameter (`"entity"`, `"pii"`
or `"both"`):

- **Binary** (`pii_precision`, `pii_recall`, `pii_f`): PII vs `O` per
  character, regardless of entity type. A prediction with the wrong
  type still covers its characters here.
- **Per type** (`per_type`): precision/recall within each entity type.
  A wrong-type prediction is a false positive for the predicted type
  and a false negative for the annotated type.

All counts in the result (`pii_predicted`, `pii_annotated`, the
`per_type` counts and the `results` confusion counter) are character
counts, not token or span counts. Whitespace inside a span is part of
the span and counts (the space in `Maria Garcia`); characters outside
every gold and predicted span are not counted. A predicted span with a
leading space covers every gold character and counts the space as one
excess character.

Types are compared exactly and every character of a span counts, so
`CharacterEvaluator` has no `generic_entities` or `skip_words`
parameters — neither could change a character score. `model_errors`
remain token-level, for the plotting and error-analysis code.

## Limitation: one label per token

The results DataFrame keeps a single predicted label (and a single span
segment) per token, so where several predicted types cover the same
token, only the segment that wins overlap resolution and labels the
token is carried in the offset columns. Binary leakage and excess are
computed from those carried segments; per-type character scores are
affected where overlapping predictions of different types cover the same
token, because the losing type's characters are attributed to the
winning segment. The same limitation affects span evaluation built on
the DataFrame. A span segment that labels no token at all (for example a
whitespace-only span) is not represented in the DataFrame, as in token
and span evaluation.

## Why a miss and an over-flag should not weigh the same

Token and span scores are symmetric: a gold entity left undetected and
a non-entity wrongly flagged both cost one error. For a
de-identification system the risks are not symmetric:

- **Leakage** (`1 - pii_recall`) is the fraction of gold PII
  characters no prediction covers. Leaked characters survive
  anonymization and can still identify a person.
- **Excess** (`1 - pii_precision`) is the fraction of predicted
  characters outside gold PII. Excess characters are over-redaction:
  they cost utility, not privacy.

A change can improve a symmetric score while leaking more — for
example, dropping a noisy recognizer raises precision and F-score but
leaves its true positives uncovered. Reporting leakage and excess
next to the typed token/span score makes that trade visible: gate a
recognizer change on leakage not rising, then compare typed scores.

Character scores also move smoothly where span scores step: covering
half of a long entity earns half its characters here, while span
evaluation counts it as matched or not at the IoU threshold. Merging
or splitting adjacent fragments, by contrast, moves typed span scores
while leaving binary character coverage unchanged — one more reason to
report the levels together rather than pick one.
