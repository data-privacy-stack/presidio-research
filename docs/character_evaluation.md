# Character Evaluation in Presidio Evaluator

Character evaluation is the third evaluation level, next to
[token evaluation](token_evaluation.md) and
[span evaluation](span_evaluation.md). Predictions and annotations are
compared per character: a character is covered when it falls inside a
token labelled with an entity type. No spans are reconstructed, so the
span-id columns span evaluation needs are not required.

```python
from presidio_evaluator.evaluation import CharacterEvaluator

evaluator = CharacterEvaluator()
result = evaluator.calculate_score_on_df(mapped_df, beta=2)
leakage = 1 - result.pii_recall
excess = 1 - result.pii_precision
```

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
counts, not token or span counts. Whitespace between tokens belongs to
no token and is not counted.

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
