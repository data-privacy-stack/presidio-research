# OpenMed recipe evaluation

Evaluates the notebook 5 OpenMed configuration as a recipe,
head-to-head against vanilla Presidio, with the merge step
ablated and the same predictions also run through the repo's
`SpanEvaluator` / `CanonicalMapper`.

Reproduce: `examples/openmed_recipe/evaluate_openmed_recipe.py`
(scoring, sampling, label mappings, composition, ablation,
bootstrap) and `notebooks/7_Evaluate_OpenMed_Recipe.ipynb`
(repo-evaluator run). Recipe code:
`examples/openmed_recipe/openmed_recipe.py`, unit tests in
`examples/openmed_recipe/test_merge_adjacent.py`.

## Verdict up front

- **Synth (notebook 5's dataset): OpenMed-replace (434M) wins.**
  Typed F1 0.527 → **0.576**, leakage 43.7% → **10.6%**. Hybrid
  trades F1 back (0.522) for the lowest leakage (7.7%).
- **ai4privacy: OpenMed loses typed F1** (0.366 → 0.323 replace,
  0.335 hybrid) but still cuts leakage roughly in half
  (34.5% → 20.3% / 16.6%). Excess redaction rises.
- **The merge step is span granularity, not detection.** Without
  merging adjacent same-type spans, OpenMed synth typed F1 is
  0.403; with merging, 0.576. Token- and character-level binary
  scores are identical with and without merging (ablation
  below), so the typed-F1 jump must not be quoted as detecting
  more PII. The leakage/coverage gain over vanilla is real at
  every level.
- **Smaller 149M model:** synth typed F1 0.520 (below vanilla),
  leakage 17.3%, batched CPU 0.28 s/doc vs 0.67 s/doc for 434M.
  A latency compromise, not a quality replacement.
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
enhancement (e.g. CREDIT_CARD/PHONE_NUMBER near context
words) that the vanilla cache scores below the composed
set — composition slightly understates pattern-recognizer
recall, it does not invent spans.
Context-enhancement scores come from the vanilla run; that is
the one approximation. Thresholds swept post-hoc on HF scores.

Scoring: typed character span IoU ≥ 0.75, exclusive same-type
assignment; leakage = gold PII characters no prediction covers
/ gold characters; excess = predicted non-gold characters /
predicted characters. Scored universe: mapped gold types plus
US_BANK_NUMBER (predicted by default, no synth gold). Gold
mapping synth: GPE/STREET_ADDRESS → LOCATION, DOMAIN_NAME →
URL, others identity; ORGANIZATION/TITLE/AGE/ZIP_CODE gold
excluded as context. ai4privacy mapping is lossy (name parts →
PERSON fragments, address components → LOCATION,
SOCIALNUMBER → US_SSN, DRIVERLICENSE → US_DRIVER_LICENSE;
USERNAME/IDCARD/PASSPORT/PASS/SEX/TITLE/POSTCODE/GEOCOORD
excluded as context) — read ai4privacy deltas, not absolutes.

Datasets: `data/synth_dataset_v2.json` (1,500; sha256
ec08a771…), ai4privacy pii-masking-300k English validation
deterministic sample n=1,500, seed 20261215
(`random.Random(seed).sample` over row indices; sampling code
in `evaluate_openmed_recipe.py`). Splits: stable-hash
tuning/holdout (synth 1048/452, ai4privacy 1045/455).

Versions: presidio-analyzer 2.2.366, transformers 5.27.1,
torch 2.16.0+cpu, spacy 3.8.21, en_core_web_lg 3.8.0, 434M
model rev df7af99, 149M model rev 732b1c5.

Training-data note: both OpenMed model cards state training
on NVIDIA Nemotron-PII; neither mentions ai4privacy. Overlap
between Nemotron-PII and ai4privacy cannot be ruled out from
the cards, so treat ai4privacy as potentially
contaminated-until-proven-otherwise; the synth result does not
depend on it. Both datasets here are synthetic — no real-data
claim.

## Threshold sweep (tuning split only, merged)

| Config | Dataset | 0.0 | 0.3 | 0.5 | 0.7 | 0.85 |
|---|---|---:|---:|---:|---:|---:|
| openmed | synth | 0.587 | 0.587 | 0.577 | 0.552 | 0.526 |
| hybrid | synth | 0.525 | 0.527 | 0.522 | 0.511 | 0.504 |
| openmed | ai4privacy | 0.318 | 0.318 | 0.318 | 0.313 | 0.304 |
| hybrid | ai4privacy | 0.329 | 0.328 | 0.328 | 0.325 | 0.319 |

The threshold is **inert below 0.5**: 0.0 and 0.3 score the
same in all four rows. 0.3 is the recognizer default /
notebook value, not a tuned optimum, and is kept for that
reason. Headline numbers use 0.3 throughout.

## Headline results (full set, IoU 0.75, merged)

| Dataset | Config | F1 | P | R | Leakage | Excess |
|---|---|---:|---:|---:|---:|---:|
| synth | vanilla | 0.527 | 0.522 | 0.532 | 0.437 | 0.167 |
| synth | **openmed 434M** | **0.576** | 0.591 | 0.561 | 0.106 | 0.117 |
| synth | hybrid 434M | 0.522 | 0.461 | 0.602 | **0.077** | 0.184 |
| synth | openmed 149M | 0.520 | 0.533 | 0.509 | 0.173 | 0.120 |
| synth | hybrid 149M | 0.513 | 0.449 | 0.599 | 0.123 | 0.184 |
| ai4privacy | vanilla | **0.366** | 0.332 | 0.409 | 0.345 | 0.271 |
| ai4privacy | openmed 434M | 0.323 | 0.287 | 0.369 | 0.203 | 0.340 |
| ai4privacy | hybrid 434M | 0.335 | 0.281 | 0.416 | **0.166** | 0.361 |
| ai4privacy | openmed 149M | 0.294 | 0.268 | 0.326 | 0.266 | 0.334 |
| ai4privacy | hybrid 149M | 0.324 | 0.275 | 0.393 | 0.212 | 0.350 |

Holdout (434M): synth vanilla 0.516 / openmed 0.550 / hybrid
0.512 (leakage 0.426 / 0.103 / 0.074); ai4privacy vanilla
0.380 / openmed 0.333 / hybrid 0.351 (leakage 0.328 / 0.203 /
0.160). Direction replicates on holdout both datasets.
149M synth holdout: openmed 0.502 (leakage 0.164), hybrid
0.501 (leakage 0.110).

Paired bootstrap vs vanilla (sample-level, seed 20261215,
2000 resamples, full set, 434M):

| Dataset | Config | ΔF1 mean [95% CI] | ΔLeakage pp [95% CI] |
|---|---|---|---|
| synth | openmed | +0.048 [+0.024, +0.073] | −33.0 [−35.1, −30.8] |
| synth | hybrid | −0.005 [−0.024, +0.013] | −35.9 [−38.0, −33.8] |
| ai4privacy | openmed | −0.044 [−0.058, −0.028] | −14.2 [−15.9, −12.7] |
| ai4privacy | hybrid | −0.031 [−0.044, −0.019] | −17.9 [−19.3, −16.6] |

Leakage improvement is large and significant everywhere; F1
gain is synth-only and significant there, F1 loss on
ai4privacy is also significant.

## Merge ablation

Typed F1 / leakage / token-binary F1, merged vs unmerged
(full set, threshold 0.3):

| Dataset | Config | Typed F1 unmerged → merged | Leakage | Token-binary F1 (both) |
|---|---|---:|---:|---:|
| synth | vanilla | 0.527 → 0.522 | 0.437 | 0.598 |
| synth | openmed | 0.403 → **0.576** | 0.108 → 0.106 | 0.902 |
| synth | hybrid | 0.395 → 0.522 | 0.079 → 0.077 | 0.868 |
| ai4privacy | vanilla | 0.366 → 0.365 | 0.345 | 0.610 |
| ai4privacy | openmed | 0.353 → 0.323 | 0.203 | 0.717 |
| ai4privacy | hybrid | 0.366 → 0.335 | 0.166 | 0.717 |

As expected, most of the merge gain disappears at token
level — in fact all of it: token- and character-binary scores
are merge-invariant, because merging only joins fragments
that already cover the same characters. What merging fixes
is span granularity against gold schemas that annotate one
PERSON / one LOCATION span. Note the sign flips on
ai4privacy, where gold PERSON/LOCATION spans are themselves
fragments under the lossy mapping, so merging hurts typed
F1 there. Vanilla merging also slightly hurts on both
datasets; apply merging to the fragment-emitting model, not
blindly to every recognizer's output.

`merge_adjacent` edge cases (unit-tested): fragments join
only across a gap of "", " ", "," or "."; a hyphen never
joins ("Paris-London" stays two locations); a newline joins
only LOCATION fragments (address lines), never names on
consecutive lines; different types and wider gaps never
join; input results are not mutated. Restricting newline
joins to LOCATION and dropping the hyphen gap leaves every
headline number above unchanged.

## Repo evaluator (SpanEvaluator + CanonicalMapper)

Same merged predictions through the repo pipeline on synth,
IoU 0.75, beta=2 (notebook 5's setting), binary / branch /
detailed P / R / F2:

| Config | Binary P/R/F2 | Branch micro P/R/F1 | Detailed micro P/R/F1 |
|---|---|---|---|
| vanilla | 0.730 / 0.596 / 0.618 | 0.588 / 0.485 / 0.532 | 0.588 / 0.485 / 0.532 |
| openmed | 0.803 / 0.638 / 0.665 | 0.708 / 0.571 / **0.632** | 0.708 / 0.571 / **0.632** |
| hybrid | 0.746 / 0.726 / **0.730** | 0.546 / 0.581 / 0.563 | 0.546 / 0.581 / 0.563 |

Branch/detailed rows are micro-aggregates of the evaluator's
per-type counts (its headline `pii_*` fields are the
type-agnostic pass at every level). Branch and detailed
coincide here because the scored labels already sit at
detailed depth after mapping (CREDIT_CARD/IBAN/US_BANK_NUMBER
→ FINANCIAL, US_SSN → SSN, NRP → NATIONALITY). Detailed
micro F1 (0.532 / 0.632 / 0.563) tracks the typed IoU table
(0.527 / 0.576 / 0.522) with the same ordering; absolute
values differ because the evaluator tokenizes, applies skip
words, and groups overlapping spans. CanonicalMapper raised
one non-blocking issue: NATIONALITY is dataset-only for the
openmed config (no NRP label), as expected.

The mapper's label universe differs from the typed scored
universe above (finer gold labels, branch projection), so
compare levels and config ordering, not absolutes against
the typed table. Notebook 7 reproduces this run.

## Notebook 5 claim check (binary F2 0.91)

Notebook 5 (same synth file, sha256 identical) reports
binary F2 0.91, P 0.921, R 0.907 at the binary level of
`SpanEvaluator` (IoU 0.75, beta=2) under CanonicalMapper,
with finer labels, extra title/year/age recognizers,
threshold 0.3, and several recognizers removed. Under our
scored universe the same evaluator gives binary F2 0.665
(openmed) / 0.730 (hybrid) — the notebook's finer label
universe and recognizer set explain most of the gap to
0.91. Character-level binary F2 is 0.892 / 0.899 and
token-binary F2 0.879 / 0.888, close to 0.91; typed span
F1 is 0.576.
Conclusion: 0.91 is a binary coverage-level score, not
typed detection accuracy — quoting it without the level
would mislead. A follow-up should state the level in
notebook 5 itself.

## Per-entity F1 (full, 434M)

Synth (vanilla / openmed / hybrid): LOCATION
0.260/**0.468**/0.414, DATE_TIME 0.306/**0.475**/0.282,
PERSON **0.759**/0.684/0.644, NRP 0.615/0.000/0.615,
CREDIT_CARD 0.871/0.908/0.908, PHONE 0.651/0.616/0.616,
URL 0.602 all, US_SSN 1.000/0.970/0.970, IP
1.000/0.933/0.933, EMAIL/IBAN 1.000 all,
US_DRIVER_LICENSE 0.063/0.079/0.079, US_BANK_NUMBER 0 all
(no gold; FPs remain in every config).

ai4privacy: PERSON 0.201/0.220/**0.282**, LOCATION
**0.328**/0.185/0.241, DATE_TIME **0.510**/0.433/0.412,
PHONE 0.336/**0.374**/0.374, US_SSN 0.347/**0.373**/0.373,
US_DRIVER_LICENSE 0.152/**0.166**/0.166, EMAIL
0.979/0.975/0.975, IP 0.985/0.792/0.792.

Where OpenMed wins: synth LOCATION/DATE_TIME (spaCy's
weakest), ai4privacy PERSON/PHONE/SSN/license. Where it
loses: synth PERSON (spaCy lg is strong there), NRP
entirely (no OpenMed label — hybrid keeps it), ai4privacy
LOCATION/DATE_TIME, IP_ADDRESS (OpenMed spans include
leading space/punctuation, e.g. ` Seattle,`, which also
costs IoU on short spans).

## Error clusters (top, full set, 434M)

- openmed/synth: FN LOCATION multiword 265, FP LOCATION
  multiword 220, FN PERSON 148, FP US_BANK_NUMBER digits
  126 (pattern recognizer, unchanged), FP
  US_DRIVER_LICENSE 101.
- hybrid/synth: same plus FP DATE_TIME multiword 112
  (spaCy relative phrases return).
- openmed/ai4privacy: FN LOCATION 849, FP URL
  domain-after-@ 449 (pattern recognizer), FN PERSON ~836
  across two clusters, FP LOCATION 388, FP bank/SSN digit
  collisions 369 each.

## Latency / size (4 vCPU, ~1.5 shared cores, CPU only)

- 434M: model file 1.74 GB (fp32), process RSS ~2.3 GB,
  engine build/cold start ~26 s. Real AnalyzerEngine synth
  mean 2.7 s/doc (n=20) vs vanilla mean 26 ms/doc.
  Batched HF-only: synth 0.67 s/doc, ai4privacy
  3.73 s/doc (mean 426 chars vs synth 84).
- 149M: model file 0.60 GB. Batched HF-only synth
  0.28 s/doc (2.4× faster than 434M); ai4privacy
  1.13 s/doc (434M: 3.73). Still not interactive CPU
  serving.
- No GPU was available in this environment, so there is
  no GPU latency number; batching helps ~4× vs per-doc
  engine calls but does not make CPU interactive.

## Recipe

`examples/openmed_recipe/openmed_recipe.py`: remove
SpacyRecognizer (or keep for hybrid), add
HuggingFaceNerRecognizer with the label mapping +
threshold 0.3 + aggregation "first", then merge adjacent
same-type spans before anonymizing/scoring.

When NOT to use it: low-latency CPU serving; NRP-heavy
schemas (replace config has no NRP); typed-accuracy-
critical ai4privacy-like data (F1 drops);
memory-constrained deployments. When to use it:
leakage/coverage is the priority, synth-like structured
documents, LOCATION/DATE_TIME recall matters, batch or GPU
available. Hybrid is the safer default when spaCy
PERSON/NRP quality must be retained and excess redaction
is acceptable. The 149M variant trades most of the F1
gain for 2.4× batched throughput while keeping much of
the leakage cut.

Known limits: both datasets synthetic; ai4privacy mapping
lossy and possible training overlap unconfirmed (above);
composition approximation for context scores (200-doc
validation above); OpenMed spans include leading
space/punctuation; postcode fragments don't merge into
LOCATION (different type); quantization untested; no
real-data evaluation.
