---
title: Span Matching Strategies in Presidio Evaluator
description: Span assignment, overlap scenarios, and counting rules for PII evaluation.
---

This document explains how the span evaluation works in Presidio Evaluator, focusing on different overlap scenarios
between annotated and predicted spans.

With span evaluation, there could be multiple different scenarios of span overlaps: Overlap with zero spans, overlap
with one span, overlap with multiple spans. In addition, overlaps could occur with spans of the same entity type, spans
of different types, or one span overlapping with multiple spans from multiple types. This document will break down the
different overlap scenarios, and the expected aggregations on each scenario.

## Key Concepts

- **Span**: A continuous sequence of tokens representing an entity
- **IoU (Intersection over Union)**: Measures the overlap between spans
- **Threshold**: Minimum IoU value to consider a match

## General Cases:

When comparing spans, the following general cases are considered:

1. ** High IoU, same type**: If the IoU is above a certain threshold (e.g., 0.75), the spans are considered a match.
2. ** High IoU, different type**: If the IoU is above the threshold but the types differ, it counts as a false positive
   for the predicted type and a false negative for the annotated type.
3. ** Low IoU**: If the IoU is below the threshold, it counts as *both* a false positive and a false negative,
   regardless of type.
4. **No Overlap**: If there is no overlap with a given annotation, it counts as a false negative for the annotation. If
   there is no overlap with a prediction, it counts as a false positive for the prediction.

## Basic Overlap Scenarios

### 1. Exact Match (Same Type, High IoU)

When a predicted span correctly matches an annotated span:

- **Example**:
    - Text: "John Smith visited Boston"
    - Annotation: [PERSON, PERSON, O, O]
    - Prediction: [PERSON, PERSON, O, O]
- **Result**: True Positive (TP)

### 2. Missing Entity (No Prediction)

When an annotated entity has no corresponding prediction:

- **Example**:
    - Text: "John Smith visited Boston"
    - Annotation: [PERSON, PERSON, O, LOCATION]
    - Prediction: [PERSON, PERSON, O, O]
- **Result**: False Negative (FN) for "Boston"

### 3. False Detection (No Annotation)

When a prediction has no corresponding annotation:

- **Example**:
    - Text: "The report was filed yesterday"
    - Annotation: [O, O, O, O, O]
    - Prediction: [O, ORGANIZATION, O, O, O]
- **Result**: False Positive (FP) for "report"

### 4. Type Mismatch (Different Type, High IoU)

When there's significant overlap but entity types differ:

- **Example**:
    - Text: "New York is a city"
    - Annotation: [LOCATION, LOCATION, O, O, O]
    - Prediction: [ORGANIZATION, ORGANIZATION, O, O, O]
- **Result**: Both FN for LOCATION and FP for ORGANIZATION

### 5. Partial Match (Low IoU)

When there's insufficient overlap between spans, they are treated as both false negatives and false positives:

- **Same Type Example (Scenario 5a)**:
    - Text: "John Smith Johnson visited"
    - Annotation: [PERSON, PERSON, PERSON, O]
    - Prediction: [PERSON, O, O, O]
    - IoU: 0.33 (below threshold of 0.75)
    - Result: Both FN (annotation not detected) and FP (prediction counted as separate entity)
    - num_predicted: +1 (prediction is counted)
    - Confusion matrix: (PERSON, O) and (O, PERSON)

- **Different Type Example (Scenario 5b)**:
    - Text: "New York Mets won"
    - Annotation: [ORGANIZATION, ORGANIZATION, ORGANIZATION, O]
    - Prediction: [LOCATION, O, O, O]
    - IoU: 0.2 (below threshold)
    - Result: FN for ORGANIZATION and FP for LOCATION
    - num_predicted: +1 (prediction is counted)
    - Confusion matrix: (ORGANIZATION, O) and (O, LOCATION)

## Multiple Span Scenarios

A single prediction span may overlap several annotations, but it is assigned to
only one before scoring. Assignment prefers a same-type match meeting the IoU
threshold, then the greatest IoU. Ties prefer the same type, then the earliest
annotation (followed by its end and type), independently of input order.
Recall is judged per annotation using only its assigned predictions; precision
counts each prediction once in `num_predicted`. For example, gold `NAME NAME AGE`
on `"John Smith 32"` produces two spans. A single `NAME` prediction covering all
three tokens is one prediction. At threshold 1.0 it matches neither annotation:
one FP, two FNs. At threshold 0.5 it matches only the name: one TP, one FN, no FP.

When an annotation has multiple assigned prediction spans:

### 1. Multiple Spans of Same Type

Spans of the same type are combined, and their collective IoU is calculated.
The annotation is scored with the higher of the combined IoU and the best
individual IoU, and only that selection receives credit: all spans when the
combined IoU is at least as high, otherwise only the best individual span.
The evaluator does not try other subsets. Each span counts once in
`num_predicted`, and each uncredited span is a false positive.

For example, at a character IoU threshold of 0.9, `Alexander Christopher Montgomery`
scores 0.941 against `Alexander Christopher Montgomery J`. Adding `J Smith`
lowers the combined score to 0.850, and adding `J Li` lowers it to 0.919. In
both cases the first span earns the match and the other span counts as one FP,
even though the `J Li` group would pass on its own.

- **Example**:
    - Text: "New York Mets"
    - Annotation: [ORGANIZATION, ORGANIZATION, ORGANIZATION]
    - Prediction: [ORGANIZATION, O, ORGANIZATION]
    - Combined IoU = 0.67
    - If threshold = 0.5: Treated as a match — 1 TP; both spans are credited
      (num_predicted: +2, FP: 0)
    - If threshold = 0.75: Treated as a miss — 1 FN; each failed span is its
      own false positive (num_predicted: +2, FP: +2)

### 2. Multiple Spans of Different Types

Each entity type is evaluated separately against the annotation. A wrong type
is scored the same way as the annotation's own type (the higher of its combined
and best individual IoU); if it reaches the threshold, only its winning
selection fills the wrong-type cell and its other spans fall to the `"O"` row:

- **Example**:
    - Text: "John Smith Johnson"
    - Annotation: [PERSON, PERSON, PERSON]
    - Prediction: [PERSON, LOCATION, PERSON]
    - PERSON IoU = 0.67, LOCATION IoU = 0.33
    - If threshold = 0.5: PERSON is a match but wrong type for LOCATION portion
    - Result: TP for PERSON, FP for LOCATION

## One Prediction Overlapping Multiple Annotations

The mirror case is a single prediction overlapping several annotations. Only
the annotation selected by exclusive assignment can use that prediction:

- The selected annotation is a TP if the prediction has the same type and
  meets the IoU threshold; otherwise it is an FN.
- Other annotations without assigned predictions are FNs.
- The prediction is counted once in `num_predicted`: credited if it matches
  its assigned annotation, otherwise a single FP.

For example, gold PERSON spans \[John Smith\] and \[Mary Jones\] overlap one
PERSON prediction over "John Smith met Mary Jones" (IoU ≈ 0.4 per annotation).
Equal IoUs assign it to the earlier span, "John Smith". At threshold 0.3:
1 TP, 1 FN, no FP, num_predicted 1. At threshold 0.9: 2 FN, 1 FP.
A qualifying wrong-type prediction instead produces one wrong-type cell and
one `(PERSON, "O")` cell, not two wrong-type cells.

## Real-world Examples

### Example 1: Complex Name with Multiple Parts

- **Text**: "Dr. Jane Smith-Johnson, PhD."
- **Annotation**: [TITLE, PERSON, PERSON, PERSON, O, TITLE]
- **Prediction**: [TITLE, PERSON, PERSON, O, O, O]
- **Result**:
    - TP for TITLE "Dr."
    - TP for PERSON parts "Jane Smith" (combined IoU > threshold)
    - FN for "PhD." part

### Example 2: Address with Mixed Types

- **Text**: "123 Main Street, New York, NY 10001"
- **Annotation**: [ADDRESS, ADDRESS, ADDRESS, ADDRESS, ADDRESS, ADDRESS, ADDRESS]
- **Prediction**: [ADDRESS, ADDRESS, ADDRESS, LOCATION, LOCATION, LOCATION, ADDRESS]
- **Result**:
    - ADDRESS is a TP if the higher of the combined and best individual IoU meets the threshold, otherwise an FN
    - LOCATION is counted as a FP
