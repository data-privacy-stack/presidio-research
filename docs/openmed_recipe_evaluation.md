# OpenMed recipe evaluation

Evaluates the notebook 5 OpenMed configuration as a recipe,
head-to-head against vanilla Presidio. All scores are from
this repo's `SpanEvaluator` (IoU 0.75): per-entity
precision/recall/F1 micro-aggregated from the evaluator's
per-type counts, and binary PII-vs-O precision/recall/F1/F2.
No other scoring is used in the script, notebook, or this doc.

Reproduce: `examples/openmed_recipe/evaluate_openmed_recipe.py`
(sampling, label mappings, composition, ablation) and
`notebooks/7_Evaluate_OpenMed_Recipe.ipynb`. Recipe code:
`examples/openmed_recipe/openmed_recipe.py`, unit tests in
`examples/openmed_recipe/test_merge_adjacent.py`.

## Verdict up front

- **Synth (notebook 5's dataset): OpenMed-replace (434M) wins.**
  Entity F1 0.524 → **0.682**, binary F2 0.624 → 0.732.
  Hybrid has the best binary F2 (**0.786**) at lower entity
  F1 (0.606).
- **ai4privacy: OpenMed also wins entity F1** (0.396 →
  **0.508** replace, 0.498 hybrid); hybrid binary F2 is best
  (**0.656** vs vanilla 0.509).
- **`merge_adjacent` is optional and off for the headline
  numbers.** Under `SpanEvaluator`, merging adjacent
  same-type fragments *lowers* entity F1 and binary F2 for
  the OpenMed configs on both datasets (ablation below):
  the evaluator already aggregates overlapping fragments
  against a gold span, so pre-merging only removes matches.
  Keep merging available for consumers that need one span
  per entity (e.g. anonymizer input granularity), not as a
  scoring improvement.
- Cost (434M): 1.74 GB model, ~2.3 GB RSS, seconds/doc on CPU
  vs ~26 ms/doc vanilla. Batch/offline or GPU recipe, not a
  drop-in low-latency replacement. No GPU was available for
  this evaluation, so no GPU latency number is claimed.

## Configs (exactly defined)

1. **vanilla** — default Presidio, spaCy `en_core_web_lg` NER +
   all predefined pattern recognizers.
2. **openmed** — same, but `SpacyRecognizer` removed and
   `HuggingFaceNerRecognizer(OpenMed/OpenMed-PII-SuperClinical-Large-434M-v1,
   aggregation_strategy="first", threshold=0.3)` added.
3. **hybrid** — vanilla intact (spaCy NER kept) + OpenMed
   recognizer added. SpaCy still supplies NRP and DATE_TIME
   spans OpenMed misses; same-type overlaps dedupe by score.

Label mapping (full table in `openmed_recipe.py`): notebook 5's
mapping projected onto Presidio types — first/last name →
PERSON; city/state/country/county/street → LOCATION; postcode →
ZIP_CODE; company → ORGANIZATION; date/time/date_of_birth →
DATE_TIME; email/phone/url/card/ssn/ipv4/ipv6 to their Presidio
types; remaining OpenMed labels kept under their own types and
excluded from scoring, counted in the run output.

Method: vanilla predictions from the real `AnalyzerEngine`.
OpenMed spans from batched HF inference (batch 32,
length-sorted; per-doc engine inference measured 2.7 s/doc
mean on synth CPU) composed with vanilla predictions:
openmed = vanilla non-spaCy predictions + HF spans, hybrid =
all vanilla predictions + HF spans, same-type overlap dedupe
keeping the highest score. Composition validated against the
real engine on 200 randomly sampled synth docs (seed
20261215): 179/200 docs exact scored-span agreement, span
Jaccard 0.937 (400/427). The differences are almost all
pattern-recognizer spans the real engine adds via context
enhancement that the vanilla cache scores below the composed
set — composition slightly understates pattern-recognizer
recall, it does not invent spans.
Context-enhancement scores come from the vanilla run; that is
the one approximation. Thresholds swept post-hoc on HF scores.

Scoring: `SpanEvaluator(iou_threshold=0.75)` over the scored
universe (mapped gold types plus US_BANK_NUMBER, predicted by
default with no synth gold). Gold mapping synth:
GPE/STREET_ADDRESS → LOCATION, DOMAIN_NAME → URL, others
identity; ORGANIZATION/TITLE/AGE/ZIP_CODE gold excluded as
context. ai4privacy mapping is lossy (name parts → PERSON
fragments, address components → LOCATION, SOCIALNUMBER →
US_SSN, DRIVERLICENSE → US_DRIVER_LICENSE;
USERNAME/IDCARD/PASSPORT/PASS/SEX/TITLE/POSTCODE/GEOCOORD
excluded as context) — read ai4privacy deltas, not absolutes.
Per-entity F1 is shown as "—" where the evaluator has no
true positives for a type (e.g. US_BANK_NUMBER has no gold).

Datasets: `data/synth_dataset_v2.json` (1,500; sha256
ec08a771…), ai4privacy pii-masking-300k English validation
deterministic sample n=1,500, seed 20261215
(`random.Random(seed).sample` over row indices; sampling code
in `evaluate_openmed_recipe.py`). Splits: stable-hash
tuning/holdout (synth 1048/452, ai4privacy 1045/455).

Versions: presidio-analyzer 2.2.366, transformers 5.27.1,
torch 2.16.0+cpu, spacy 3.8.21, en_core_web_lg 3.8.0, 434M
model rev df7af99.

Training-data note: the OpenMed model card states training
on NVIDIA Nemotron-PII; it does not mention ai4privacy.
Overlap between Nemotron-PII and ai4privacy cannot be ruled
out from the card, so treat ai4privacy as potentially
contaminated-until-proven-otherwise; the synth result does
not depend on it. Both datasets here are synthetic — no
real-data claim.

## Threshold sweep (tuning split only, merged, entity F1)

| Config | Dataset | 0.0 | 0.3 | 0.5 | 0.7 | 0.85 |
|---|---|---:|---:|---:|---:|---:|
| openmed | synth | 0.647 | 0.645 | 0.640 | 0.617 | 0.573 |
| openmed | ai4privacy | 0.441 | 0.442 | 0.439 | 0.432 | 0.419 |
| hybrid | synth | 0.581 | 0.581 | 0.581 | 0.574 | 0.556 |
| hybrid | ai4privacy | 0.445 | 0.445 | 0.443 | 0.438 | 0.427 |

The threshold is **nearly inert below 0.5**: 0.0 and 0.3 score
within 0.002 in all four rows. 0.3 is the recognizer default /
notebook value, not a tuned optimum, and is kept for that
reason. Headline numbers use 0.3 throughout.

## Headline results (full set, SpanEvaluator IoU 0.75, unmerged)

| Dataset | Config | Entity F1 | Entity P | Entity R | Binary P | Binary R | Binary F2 |
|---|---|---:|---:|---:|---:|---:|---:|
| synth | vanilla | 0.524 | 0.582 | 0.476 | 0.762 | 0.597 | 0.624 |
| synth | openmed | 0.682 | 0.739 | 0.633 | 0.839 | 0.710 | 0.732 |
| synth | hybrid | 0.606 | 0.586 | 0.628 | 0.786 | 0.786 | 0.786 |
| ai4privacy | vanilla | 0.396 | 0.426 | 0.370 | 0.588 | 0.492 | 0.509 |
| ai4privacy | openmed | 0.508 | 0.499 | 0.517 | 0.612 | 0.614 | 0.613 |
| ai4privacy | hybrid | 0.498 | 0.462 | 0.540 | 0.598 | 0.672 | 0.656 |

Holdout entity F1 (merged, as run): synth vanilla
0.503 / openmed 0.589 / hybrid
0.529; ai4privacy vanilla 0.423 /
openmed 0.427 / hybrid 0.438.
Direction replicates on holdout both datasets.

## Merge ablation

`merge_adjacent` is optional. Entity F1 / binary F2, unmerged
→ merged (full set, threshold 0.3):

| Dataset | Config | Entity F1 unmerged | Entity F1 merged | Binary F2 unmerged | Binary F2 merged |
|---|---|---:|---:|---:|---:|
| synth | vanilla | 0.524 | 0.523 | 0.624 | 0.623 |
| synth | openmed | 0.682 | 0.628 | 0.732 | 0.670 |
| synth | hybrid | 0.606 | 0.565 | 0.786 | 0.735 |
| ai4privacy | vanilla | 0.396 | 0.406 | 0.509 | 0.505 |
| ai4privacy | openmed | 0.508 | 0.437 | 0.613 | 0.523 |
| ai4privacy | hybrid | 0.498 | 0.443 | 0.656 | 0.579 |

Merging lowers both scores for the OpenMed configs on both
datasets under `SpanEvaluator`, because the evaluator
aggregates overlapping prediction fragments against a gold
span (cumulative IoU); pre-merged spans lose those matches.
Vanilla is roughly unchanged. Use `merge_adjacent` only when
a downstream consumer needs one span per entity, and expect
the evaluator numbers above, not an improvement.

`merge_adjacent` edge cases (unit-tested): fragments join
only across a gap of "", " ", "," or "."; a hyphen never
joins ("Paris-London" stays two locations); a newline joins
only LOCATION fragments (address lines), never names on
consecutive lines; different types and wider gaps never
join; input results are not mutated.

## Notebook 5 claim check (binary F2 0.91)

Notebook 5 (same synth file, sha256 identical) reports
binary F2 0.91, P 0.921, R 0.907 at the binary level of
`SpanEvaluator` (IoU 0.75, beta=2) under CanonicalMapper,
with finer labels, extra title/year/age recognizers,
threshold 0.3, and several recognizers removed. Under our
scored universe the same evaluator gives binary F2 0.732
(openmed) / 0.786 (hybrid), unmerged. The notebook's finer
label universe and recognizer set explain most of the gap
to 0.91. Conclusion: 0.91 is a binary coverage-level score
under that label universe, not entity-level detection
accuracy — quoting it without the level would mislead. A
follow-up should state the level in notebook 5 itself.

## Per-entity F1 (full, 434M, unmerged, vanilla/openmed/hybrid)

Synth: CREDIT_CARD —/0.130/0.054, DATE_TIME 0.410/0.621/0.467, EMAIL_ADDRESS 0.979/0.990/0.957, IBAN_CODE 0.976/1.000/0.976, IP_ADDRESS 0.667/0.636/0.636, LOCATION 0.265/0.623/0.526, NRP 0.615/—/0.626, PERSON 0.766/0.855/0.789, PHONE_NUMBER 0.420/0.529/0.387, URL 0.986/0.825/0.806, US_BANK_NUMBER —/—/—, US_DRIVER_LICENSE 0.066/0.066/0.066, US_SSN 0.933/0.903/0.903.

ai4privacy: CREDIT_CARD —/—/—, DATE_TIME 0.571/0.606/0.593, EMAIL_ADDRESS 0.893/0.893/0.889, IP_ADDRESS 0.777/0.675/0.667, LOCATION 0.316/0.515/0.520, NRP —/—/—, PERSON 0.204/0.592/0.541, PHONE_NUMBER 0.329/0.423/0.407, URL —/—/—, US_BANK_NUMBER —/—/—, US_DRIVER_LICENSE 0.167/0.214/0.206, US_SSN 0.407/0.358/0.344.

Where OpenMed wins: synth LOCATION/DATE_TIME/PERSON,
ai4privacy PERSON/LOCATION/DATE_TIME/PHONE. Where it loses:
NRP entirely (no OpenMed label — hybrid keeps it),
IP_ADDRESS, and CREDIT_CARD under the evaluator's
tokenization (vanilla scores no true positives there either).

## Latency / size (4 vCPU, ~1.5 shared cores, CPU only)

- 434M: model file 1.74 GB (fp32), process RSS ~2.3 GB,
  engine build/cold start ~26 s. Real AnalyzerEngine synth
  mean 2.7 s/doc (n=20) vs vanilla mean 26 ms/doc.
  Batched HF-only: synth 0.67 s/doc, ai4privacy
  3.73 s/doc (mean 426 chars vs synth 84).
- No GPU was available in this environment, so there is
  no GPU latency number; batching helps ~4× vs per-doc
  engine calls but does not make CPU interactive.

## Recipe

`examples/openmed_recipe/openmed_recipe.py`: remove
SpacyRecognizer (or keep for hybrid), add
HuggingFaceNerRecognizer with the label mapping +
threshold 0.3 + aggregation "first". `merge_adjacent` is
optional, for span granularity downstream; it does not
improve SpanEvaluator scores (ablation above).

When NOT to use it: low-latency CPU serving; NRP-heavy
schemas (replace config has no NRP); memory-constrained
deployments. When to use it: entity/binary detection quality
is the priority, synth-like structured documents,
LOCATION/DATE_TIME recall matters, batch or GPU available.
Hybrid is the safer default when spaCy PERSON/NRP quality
must be retained and binary recall matters most.

Known limits: both datasets synthetic; ai4privacy mapping
lossy and possible training overlap unconfirmed (above);
composition approximation for context scores (200-doc
validation above); OpenMed spans include leading
space/punctuation; quantization untested; no real-data
evaluation.
