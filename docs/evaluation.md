# Evaluation Capabilities in Presidio Evaluator

This document provides an overview of the evaluation capabilities in the Presidio Evaluator package, which helps assess
the performance of PII (Personally Identifiable Information) detection models.

## Overview

Presidio Evaluator offers a comprehensive framework for evaluating NER (Named Entity Recognition) models that identify
and classify PII entities in text.
The package supports multiple evaluation strategies to accommodate different use
cases and evaluation needs.

## Evaluation Components

The evaluation module consists of several key components:

### 1. Base Evaluator

The `BaseEvaluator` class provides the foundation for all evaluation strategies. It implements common functionality such
as:

- Comparing ground truth annotations with predictions (expects pre-mapped IO-format data from `CanonicalMapper`)
- Error detection and classification
- Calculation of global and class specific metrics (precision, recall, F-score)
- `calculate_score_on_df()` — the primary entry point, accepts a 5-column DataFrame with columns
  `sentence_id`, `token`, `annotation`, `prediction`, `start_indices` (schema produced by
  `model.predict_dataset()` and optionally processed by `CanonicalMapper.get_mapped_results_dataframe`).
  `SpanEvaluator` also needs the `annotation_span_id` and `prediction_span_id` columns, which
  `predict_dataset()` adds and `CanonicalMapper` derives when they are missing.
  The `level` parameter controls which metrics are computed: `"entity"` (per-type only), `"pii"` (global
  PII only), or `"both"` (default).

### 2. Evaluation Strategies

Presidio Evaluator supports two main evaluation strategies:

- **Token Evaluation**: Evaluates entity detection at the token level, comparing each predicted token label with its
  corresponding ground truth label.
- **Span Evaluation**: Evaluates entity detection at the entity span level, considering the boundaries and types of
  entire entities rather than individual tokens.

Each strategy has its own advantages and is suitable for different use cases.
Span evaluation is less prone to issues with multi-token entities and provides a more accurate representation of entity
boundaries,
but comes with several assumptions which might not hold for every case.
Token evaluation is simpler and widely used in traditional NER benchmarks.
For detailed information about each strategy, refer to:

- [Span Evaluation](span_evaluation.md)
- [Token Evaluation](token_evaluation.md)

It is possible to extend Presidio's evaluation capabilities by implementing custom evaluators that inherit from
`BaseEvaluator`.
For instance, one can create an evaluator that leverages LLMs (Large Language Models) as a judge to compare predicted
and actual entities.

### 3. Evaluation Results

The `EvaluationResult` class encapsulates the results of an evaluation, including:

- Confusion matrix between predicted and actual entity types (`EvaluationResult.results` — a `Counter` keyed
  by `(actual, predicted)` tuples)
- Precision, recall, and F-score metrics: global (`EvaluationResult.pii_precision`, `EvaluationResult.pii_recall`,
  `EvaluationResult.pii_f`) and per-entity-type (`EvaluationResult.per_type`)
- `EvaluationResult.per_type` is a `dict[str, PIIEvaluationMetrics]`. `PIIEvaluationMetrics` is a dataclass
  with fields: `precision`, `recall`, `f_beta`, `num_predicted`, `num_annotated`, `true_positives`,
  `false_positives`, `false_negatives`.
- Convenience methods:
  - `to_confusion_matrix()` → `(entities, confmatrix)` — list of entity names and 2-D count matrix
  - `to_confusion_df()` → `pd.DataFrame` — confusion matrix with precision / recall margins
  - `to_log()` → `dict` — flat metrics dict suitable for experiment tracking
- Detailed error information for analysis, such as the error type (false positive, false negative, wrong entity type)
  and the context of the error.

#### Global vs. Per-Entity Metrics

Global metrics provide an overall view of model performance on detecting private entities in general,
while per-entity metrics break down performance by specific entity types (e.g., PERSON, LOCATION).
This allows for targeted analysis of model strengths and weaknesses.
In the global evaluation flow, the model would be measured on how well it detects any PII entity, regardless of type.
In the per-entity evaluation flow, the model would be measured on how well it detects each specific type of PII entity,
and would penalize the model for misclassifying entities of one type as another. Since there is often some overlap
between entities (e.g. ZIP_CODE and ADDRESS or TITLE and PERSON),
the metric values might seem lower than expected, but this is a more accurate representation of the model's performance.

### 4. Error Analysis

The evaluation framework provides robust error analysis capabilities through:

- Error type classification (false positives, false negatives, wrong entity type)
- Detailed error information (context, tokens, entity types)
- Visualization tools for error analysis

### 5. Visualization

The `Plotter` class provides visualization capabilities for evaluation results:

- `plot_scores()` — per-entity precision, recall, and F-beta bar charts
- `plot_confusion_matrix(entities, confmatrix)` — heatmap of the confusion matrix
- `plot_most_common_tokens()` — most common false-positive and false-negative tokens per entity

The `Plotter` constructor accepts `display_mode="interactive"` (default, Plotly) or
`display_mode="static"` (static images suited for GitHub rendering). Pass `output_folder` to
any plotting method to save figures to disk; also set `save_as` (e.g. `"png"`) on the `Plotter`
constructor.

## Common Evaluation Workflows

### Basic End to End Evaluation Workflow

```python
from typing import List

from presidio_analyzer import AnalyzerEngine
from presidio_evaluator import InputSample
from presidio_evaluator.entity_mapping import CanonicalMapper
from presidio_evaluator.evaluation import Plotter, SpanEvaluator
from presidio_evaluator.models import PresidioAnalyzerWrapper

dataset: List[InputSample] = [...]  # Load your dataset here
f_beta = 2
analyzer = AnalyzerEngine(default_score_threshold=0.3)

# 1. Run the model to get a predictions DataFrame
model = PresidioAnalyzerWrapper(analyzer_engine=analyzer)
results_df = model.predict_dataset(dataset)

# 2. Map entity types to a shared canonical namespace
mapper = CanonicalMapper()
mapper.analyze(results_df)
mapped_results = mapper.get_mapped_results_dataframe()

# 3. Evaluate
evaluator = SpanEvaluator()
results = evaluator.calculate_score_on_df(mapped_results.detailed, beta=f_beta)

# 4. Extract confusion matrix and entities
entities, confmatrix = results.to_confusion_matrix()

# 5. Visualize results
plotter = Plotter(results=results,
                  model_name=model.name,
                  beta=f_beta)

plotter.plot_scores()
plotter.plot_most_common_tokens()
plotter.plot_confusion_matrix(entities=entities, confmatrix=confmatrix)
```

## Customization Options

The evaluation framework offers several customization options:

- **Entity Filtering**: Focus evaluation on specific entity types via `entities_to_keep` in the evaluator constructor.
- **Entity Mapping**: Use `CanonicalMapper.get_mapped_results_dataframe()` to resolve entity types to a shared
  canonical namespace before evaluation.
- **Evaluation Level**: Use the `level` parameter of `calculate_score_on_df()` to select which metrics to compute:
  `"entity"` (per-type), `"pii"` (global PII), or `"both"` (default).
- **Generic Entities**: Compare specific entities to generic entities that may not have specific types, like `"ID"` or
  `"PII"`. (only available in token evaluation)
- **Skip Words**: Configure words to ignore during evaluation. Pass `skip_words=[]` to disable, or omit to use the
  built-in default list.
- **IoU Threshold**: For span evaluation, set the threshold for entity boundary matches (default `0.9`, only available
  in span evaluation).
- **Character vs. Token-based IoU**: For span evaluation, choose between character-level (`char_based=True`, default)
  or token-level span intersection-over-union (only available in span evaluation).

## Evaluators Comparison

This section provides examples of different evaluation strategies applied to the same NER task, showing how results can
vary based on the evaluation methodology.

### Example Data

Consider this simple example:

```
Text: "United States of America"
Tokens: ["United", "States", "of", "America"]
True: [['B-LOC', 'I-LOC', 'O', 'I-LOC']]
Pred: [['B-LOC', 'I-LOC', 'I-LOC', 'I-LOC']]
```

In this example:

- The ground truth has "United States" and "America" as separate location entities
- The prediction treats the entire phrase "United States of America" as one location entity

### SemEval 2013 Evaluation

Using the `nervaluate` package which implements SemEval 2013 evaluation metrics:
source: https://github.com/MantisAI/nervaluate

```python
#pip install nervaluate
from nervaluate.evaluator import Evaluator

tokens = ["United", "States", "of", "America"]
true = [['B-LOC', 'I-LOC', 'O', 'I-LOC']]
pred = [['B-LOC', 'I-LOC', 'I-LOC', 'I-LOC']]

evaluator = Evaluator(true, pred, tags=['PER', 'ORG', 'LOC', 'DATE'], loader="list")
results = evaluator.evaluate()
print(results["overall"])
```

**Strict Evaluation (exact boundary match):**

```
- correct=0
- incorrect=1
- partial=0
- missed=0
- spurious=1
- precision=0.0000
- recall=0.0000
- f1=0.0000
```

**Partial Evaluation (partial boundary match):**

```
- correct=0
- incorrect=0
- partial=1
- missed=0
- spurious=1
- precision=0.2500
- recall=0.5000
- f1=0.3333
```

### CoNLL Evaluation

The CoNLL evaluation (used in CoNLL-2003 shared task) for the same example:
code (from https://github.com/sighsmile/conlleval):

```python
tokens = ["United", "States", "of", "America"]
true = ['B-LOC', 'I-LOC', 'I-LOC', 'I-LOC']

pred = ['B-LOC', 'I-LOC', 'I-LOC', 'I-LOC']

evaluate(true, pred)
```

**Output:**

```
processed 4 tokens with 2 phrases; found: 1 phrases; correct: 0.
accuracy: 100.00%; (non-O)
accuracy:  75.00%; precision:   0.00%; recall:   0.00%; FB1:   0.00
              LOC: precision:   0.00%; recall:   0.00%; FB1:   0.00
```

### Presidio Token Evaluator

Using Presidio's token evaluator without skip words configuration:

```python
import pandas as pd
from presidio_evaluator.evaluation import TokenEvaluator

# Build the 5-column results DataFrame directly
results_df = pd.DataFrame({
    "sentence_id": [0, 0, 0, 0],
    "token": ["United", "States", "of", "America"],
    "annotation": ["LOC", "LOC", "O", "LOC"],
    "prediction": ["LOC", "LOC", "LOC", "LOC"],
    "start_indices": [0, 7, 14, 17],
})

# Initialize evaluator and evaluate
evaluator = TokenEvaluator(skip_words=[])
final_result = evaluator.calculate_score_on_df(results_df)

print(f"Precision: {final_result.pii_precision:.4f}")
print(f"Recall: {final_result.pii_recall:.4f}")
print(f"F2: {final_result.pii_f:.4f}")
```

**Output:**

```
Precision: 0.7500
Recall: 1.0000
F2: 0.9375
```

### Presidio Token Evaluator (with skip words)

Using Presidio's token evaluator with the default skip words (which include "of"):

```python
import pandas as pd
from presidio_evaluator.evaluation import TokenEvaluator

# Build the 5-column results DataFrame directly
results_df = pd.DataFrame({
    "sentence_id": [0, 0, 0, 0],
    "token": ["United", "States", "of", "America"],
    "annotation": ["LOC", "LOC", "O", "LOC"],
    "prediction": ["LOC", "LOC", "LOC", "LOC"],
    "start_indices": [0, 7, 14, 17],
})

# Initialize evaluator with default skip words (includes "of")
evaluator = TokenEvaluator()  # skip_words=None uses the built-in default list
final_result = evaluator.calculate_score_on_df(results_df)

print(f"Precision: {final_result.pii_precision:.4f}")
print(f"Recall: {final_result.pii_recall:.4f}")
print(f"F2: {final_result.pii_f:.4f}")
```

**Output:**

```
Precision: 1.0000
Recall: 1.0000
F2: 1.0000
```

With "of" as a skip word, the token evaluator ignores this token in the evaluation, resulting in perfect precision and
recall.

### Presidio Span Evaluator (without skip words)

Using Presidio's span evaluator with no skip words:

```python
import pandas as pd
from presidio_evaluator.evaluation import SpanEvaluator

# Build the results DataFrame directly (SpanEvaluator requires span-id columns)
results_df = pd.DataFrame({
    "sentence_id": [0, 0, 0, 0],
    "token": ["United", "States", "of", "America"],
    "annotation": ["LOC", "LOC", "O", "LOC"],
    "prediction": ["LOC", "LOC", "LOC", "LOC"],
    "start_indices": [0, 7, 14, 17],
    "annotation_span_id": [0, 0, None, 1],
    "prediction_span_id": [0, 0, 0, 0],
})

# Initialize span evaluator with no skip words
evaluator = SpanEvaluator(iou_threshold=0.9, skip_words=[])
scores = evaluator.calculate_score_on_df(results_df)

print(f"Precision: {scores.pii_precision:.4f}")
print(f"Recall: {scores.pii_recall:.4f}")
print(f"F2: {scores.pii_f:.4f}")
```

**Output:**

```
Precision: 0.0000
Recall: 0.0000
F2: nan
```

The prediction is assigned to the annotation it overlaps most, "United States", with a character IoU of 13/24 = 0.54,
below the 0.9 threshold. Both annotations are false negatives and the prediction is a false positive.

The span evaluator is stricter about entity boundaries, treating "United States of America" as a different entity than
the separate "United States" and "America" entities.

### Presidio Span Evaluator (with skip words)

Skip words do not join separate spans (see [Skip Words](span_evaluation.md#skip-words)), so they do not change the
score for `"United States of America"` above. Instead, skip words drop leading or trailing stop words and punctuation
from each span before IoU is computed.

For example, when the annotation is `"United States"` and the prediction includes the leading article `"the"`
(`"the United States"`), `"the"` is in the default skip words:

```python
import pandas as pd
from presidio_evaluator.evaluation import SpanEvaluator

# Annotation covers "United States" while prediction includes the leading article "the"
results_df = pd.DataFrame({
    "sentence_id": [0, 0, 0],
    "token": ["the", "United", "States"],
    "annotation": ["O", "LOC", "LOC"],
    "prediction": ["LOC", "LOC", "LOC"],
    "start_indices": [0, 4, 11],
    "annotation_span_id": [None, 0, 0],
    "prediction_span_id": [0, 0, 0],
})

# Without skip words: character IoU is 13/17 (0.76), below the 0.9 threshold
no_skip = SpanEvaluator(iou_threshold=0.9, skip_words=[]).calculate_score_on_df(results_df)
print(
    f"Without skip words -> Precision: {no_skip.pii_precision:.4f}, "
    f"Recall: {no_skip.pii_recall:.4f}, F2: {no_skip.pii_f:.4f}"
)

# With default skip words (includes "the"): both spans normalize to "united states" (IoU = 1.0)
with_skip = SpanEvaluator(iou_threshold=0.9).calculate_score_on_df(results_df)
print(
    f"With skip words    -> Precision: {with_skip.pii_precision:.4f}, "
    f"Recall: {with_skip.pii_recall:.4f}, F2: {with_skip.pii_f:.4f}"
)
```

**Output:**

```
Without skip words -> Precision: 0.0000, Recall: 0.0000, F2: nan
With skip words    -> Precision: 1.0000, Recall: 1.0000, F2: 1.0000
```

Without skip words, `"the United States"` overlaps `"United States"` with a character IoU of 13/17 = 0.76, below the
0.9 threshold. With default skip words, `"the"` is stripped from the predicted span before normalization, giving an
exact match (IoU = 1.0).

### Key Takeaways

- Use **token evaluation** when individual token classification is most important
- Use **span evaluation** if tokenization has a negative effect on results
  and when evaluation should be done on entire PII spans rather than individual tokens
- Configure **skip words** when certain connecting words should not affect the comparison of predicted and actual
  entities.
- Adjust the **IoU threshold** in span evaluation to control the strictness of intersection-over-union matching.
