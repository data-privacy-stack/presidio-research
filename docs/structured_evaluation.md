# Structured (Column-Level) Evaluation

`StructuredEvaluator` evaluates how accurately PII **columns** in a table — or keys in a JSON
document — are identified, for example by
[presidio-structured](https://github.com/data-privacy-stack/presidio-structured). It implements
[ADR-004](adr/ADR-004-structured-pii-column-evaluation.md), which answers
[#98](https://github.com/data-privacy-stack/presidio-research/issues/98).

## Why the column is the unit

`presidio-structured` predicts one entity type per column, and its `StructuredEngine` anonymizes
only the columns in that mapping. So:

- a **missed column** (false negative) is left in the clear in full — every value in it;
- a **wrongly typed column** is still anonymized, only with a different operator;
- a **false alarm** (false positive) costs utility: one non-PII column gets anonymized.

That is why the scores are reported at three levels, and why `beta=2` (recall-weighted) is the
default:

| Level | Question it answers |
|---|---|
| binary | Did the detector flag every PII column? This is the privacy number. |
| branch | Did it get the category right (`CONTACT`, `LOCATION`, `GOVERNMENT_ID`, …)? |
| detailed | Did it get the type right at the dataset's own granularity? |

## Usage

The adapter `structured_analysis_to_results_df` turns a structured analysis plus ground truth into
a results DataFrame with one row per column (`table_id`, `column`, `annotation`, `prediction`).
It reads only `analysis.entity_mapping`, so `presidio-evaluator` never imports
`presidio-structured` — a plain `dict[str, str]` from any structured detector works the same way.
For JSON, column names are dot paths (`customer.address.city`); a list-valued key belongs in the
ground truth and scores as a miss when the builder skips it.

```python
import pandas as pd
from presidio_structured import PandasAnalysisBuilder

from presidio_evaluator.entity_mapping import CanonicalMapper
from presidio_evaluator.evaluation import StructuredEvaluator, structured_analysis_to_results_df

builder = PandasAnalysisBuilder()
results_df = pd.concat(
    [
        structured_analysis_to_results_df(
            builder.generate_analysis(df, selection_strategy="most_common"),
            ground_truth[table_id],  # {"name": "PERSON", "age": "NON_PII", ...}
            table_id=table_id,
        )
        for table_id, df in tables.items()
    ],
    ignore_index=True,
)

mapper = CanonicalMapper()
mapper.analyze(results_df)
mapped_results = mapper.get_mapped_results_dataframe()

evaluator = StructuredEvaluator()
hierarchical_results = evaluator.calculate_hierarchical_scores(mapped_results, beta=2)
```

Adapter rules:

1. One row per ground-truth column. A predicted column missing from the ground truth raises an
   error rather than being ignored, so a false positive can't fall out of the score unnoticed.
2. A column absent from `entity_mapping`, or mapped to `NON_PII`, becomes `O` (as does ground-truth
   `NON_PII`). The label has to be `O`: `CanonicalMapper` resolves the string `NON_PII` to `PII`,
   which would turn every non-PII column into a hit.
3. `skip_words` defaults to `[]`. Column names are not tokens — `name`, `age`, `address`, `zip`
   and friends are default token skip words, and keeping them would silently skip errors on
   exactly the columns that matter.

`model_errors` holds the column name in `token`, so error analysis reads
`phone: PHONE_NUMBER → PERSON`.

## Worked example

An 8-column table where `phone` is typed `PERSON`, `ssn` is missed, and `age` is a false alarm:

| Level | TP | FP | FN | Precision | Recall | F2 |
|---|---|---|---|---|---|---|
| binary | 3 | 1 | 1 | 0.75 | 0.75 | 0.75 |
| branch | 2 | 2 | 2 | 0.50 | 0.50 | 0.50 |
| detailed | 2 | 2 | 2 | 0.50 | 0.50 | 0.50 |

The binary level says three of four PII columns would be anonymized; the other two levels show the
types are wrong half the time. (The single number per level is micro-averaged from the per-type
counts; per-type precision/recall/F2 with `num_annotated` is the primary report.)

## Limitations

- Scoring by column is coarse. A correctly labelled column can still contain values the analyzer
  missed; this evaluator will not see them. Use span evaluation for free-text columns.
- Column counts are small (a dataset has around a hundred columns, not hundreds of thousands of
  tokens), so per-type numbers on rare types are noisy — read `num_annotated` next to every score.
- A result is only comparable with another if the builder configuration is recorded with it
  (`selection_strategy`, `n`, `mixed_strategy_threshold`, analyzer score threshold, spaCy model,
  and the `presidio-analyzer` / `presidio-structured` versions), e.g. via
  `ExperimentTracker.log_parameters`.
