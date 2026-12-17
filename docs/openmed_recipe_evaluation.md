# OpenMed recipe evaluation

Author: Vamsi

## Verdict up front

- **Synth (notebook 5's dataset): OpenMed-replace wins.** Typed F1
  0.527 → **0.576**, leakage 43.7% → **10.6%**. Hybrid trades F1 back
  (0.522) for the lowest leakage (7.7%).
- **ai4privacy: OpenMed loses typed F1** (0.366 → 0.323 replace,
  0.335 hybrid) but still cuts leakage roughly in half
  (34.5% → 20.3% / 16.6%). Excess redaction rises.
- **The merge step is the recipe.** Without merging adjacent
  same-type spans, OpenMed synth F1 is 0.403 (below vanilla) because
  first/last-name and street/city/state fragments fail IoU 0.75
  individually. With merging: 0.576.
- Cost: 1.74 GB model, ~2.3 GB RSS, seconds/doc on CPU vs ~26 ms/doc
  vanilla. This is a batch/offline or GPU recipe, not a drop-in
  low-latency replacement.

## Configs (exactly defined)

1. **vanilla** — default Presidio, spaCy `en_core_web_lg` NER +
   all predefined pattern recognizers. Cached predictions from
   Phase 1 (`predictions_*_lg.json`).
2. **openmed** — same, but `SpacyRecognizer` removed and
   `HuggingFaceNerRecognizer(OpenMed/OpenMed-PII-SuperClinical-Large-434M-v1,
   aggregation_strategy="first")` added; notebook 5 label mapping
   projected onto the scored universe (first/last → PERSON;
   city/state/country/county/street → LOCATION). Adjacent same-type
   spans merged (gap ≤ 1 space/punct char).
3. **hybrid** — vanilla intact (spaCy NER kept) + OpenMed recognizer
   added, same mapping + merging. SpaCy still supplies NRP and
   DATE_TIME spans OpenMed misses; both NERs' spans compete under
   same-type dedupe (highest score wins).

Method note: per-doc AnalyzerEngine inference measured 2.7 s/doc
(mean, synth, this CPU), so HF spans were produced batched
(batch 32, length-sorted) and composed with cached vanilla
predictions. Composition validated against the real engine on
20 synth docs: exact scored-span agreement (35/35). Context
enhancement scores come from the vanilla run; this is the one
approximation. Thresholds swept post-hoc on HF scores.

Scoring: character span IoU ≥ 0.75, typed, scored universe as
Phase 1; leakage/excess = character coverage axes. Datasets:
synth_dataset_v2 (1,500; sha256 ec08a771…, identical file to
presidio-research `data/`), ai4privacy English validation sample
(n=1,500, seed 20261215, lossy mapping as Phase 1). Splits:
hash tuning/holdout (synth 1048/452, ai4privacy 1045/455).

Versions: presidio-analyzer 2.2.366 (local clone), transformers
5.27.1, torch 2.16.0+cpu, spacy 3.8.21, en_core_web_lg 3.8.0,
model rev df7af99.

## Threshold sweep (tuning split only, merged)

| Config | Dataset | 0.0 | 0.3 | 0.5 | 0.7 | 0.85 | Picked |
|---|---|---:|---:|---:|---:|---:|---:|
| openmed | synth | 0.587 | **0.587** | 0.577 | 0.552 | 0.526 | 0.3 |
| hybrid | synth | 0.525 | **0.527** | 0.522 | 0.511 | 0.504 | 0.3 |
| openmed | ai4privacy | **0.318** | 0.318 | 0.318 | 0.313 | 0.304 | 0.0 |
| hybrid | ai4privacy | **0.329** | 0.328 | 0.328 | 0.325 | 0.319 | 0.0 |

0.3 (recognizer default, notebook value) is within noise of the
ai4privacy pick; recipe keeps 0.3. Holdout below uses picked
thresholds; no tuning on holdout.

## Headline results (full set, IoU 0.75)

| Dataset | Config | F1 | P | R | Leakage | Excess |
|---|---|---:|---:|---:|---:|---:|
| synth | vanilla | 0.527 | 0.522 | 0.532 | 0.437 | 0.167 |
| synth | **openmed** | **0.576** | 0.591 | 0.561 | 0.106 | 0.117 |
| synth | hybrid | 0.522 | 0.461 | 0.602 | **0.077** | 0.184 |
| ai4privacy | vanilla | **0.366** | 0.332 | 0.409 | 0.345 | 0.271 |
| ai4privacy | openmed | 0.323 | 0.287 | 0.369 | 0.203 | 0.340 |
| ai4privacy | hybrid | 0.335 | 0.281 | 0.416 | **0.166** | 0.361 |

Holdout: synth vanilla 0.516 / openmed 0.550 / hybrid 0.512
(leakage 0.426 / 0.103 / 0.074); ai4privacy vanilla 0.380 /
openmed 0.333 / hybrid 0.351 (leakage 0.328 / 0.203 / 0.160).
Direction replicates on holdout both datasets.

Paired bootstrap vs vanilla (sample-level, seed 20261215, 2000
resamples, full set):

| Dataset | Config | ΔF1 mean [95% CI] | ΔLeakage pp [95% CI] |
|---|---|---|---|
| synth | openmed | +0.048 [+0.024, +0.073] | −33.0 [−35.1, −30.8] |
| synth | hybrid | −0.005 [−0.024, +0.013] | −35.9 [−38.0, −33.8] |
| ai4privacy | openmed | −0.044 [−0.058, −0.028] | −14.2 [−15.9, −12.7] |
| ai4privacy | hybrid | −0.031 [−0.044, −0.019] | −17.9 [−19.3, −16.6] |

Leakage improvement is large and significant everywhere; F1 gain
is synth-only and significant there, F1 loss on ai4privacy is
also significant. Both datasets synthetic — no real-data claim.

## Per-entity F1 (full)

Synth (vanilla / openmed / hybrid): LOCATION 0.260/**0.468**/0.414,
DATE_TIME 0.306/**0.475**/0.282, PERSON **0.759**/0.684/0.644,
NRP 0.615/0.000/0.615, CREDIT_CARD 0.871/0.908/0.908,
PHONE 0.651/0.616/0.616, URL 0.602 all, US_SSN 1.000/0.970/0.970,
IP 1.000/0.933/0.933, EMAIL/IBAN 1.000 all,
US_DRIVER_LICENSE 0.063/0.079/0.079, US_BANK_NUMBER 0 all
(no gold; FPs remain in every config).

ai4privacy: PERSON 0.201/0.220/**0.282**, LOCATION
**0.328**/0.185/0.241, DATE_TIME **0.510**/0.433/0.412,
PHONE 0.336/**0.374**/0.374, US_SSN 0.347/**0.373**/0.373,
US_DRIVER_LICENSE 0.152/**0.166**/0.166, EMAIL 0.979/0.975/0.975,
IP 0.985/0.792/0.792. (ai4privacy PERSON/LOCATION gold is
fragmented by the lossy mapping; read deltas, not absolutes.)

Where OpenMed wins: synth LOCATION/DATE_TIME (spaCy's weakest),
ai4privacy PERSON/PHONE/SSN/license. Where it loses: synth PERSON
(spaCy lg is strong there), NRP entirely (no OpenMed label —
hybrid keeps it), ai4privacy LOCATION/DATE_TIME, IP_ADDRESS
(OpenMed spans include leading space/punctuation, e.g. ` Seattle,`,
which also costs IoU on short spans).

## Error clusters (top, full set)

- openmed/synth: FN LOCATION multiword 265, FP LOCATION multiword
  220, FN PERSON 148, FP US_BANK_NUMBER digits 126 (pattern
  recognizer, unchanged), FP US_DRIVER_LICENSE 101.
- hybrid/synth: same plus FP DATE_TIME multiword 112 (spaCy
  relative phrases return).
- openmed/ai4privacy: FN LOCATION 849, FP URL domain-after-@
  449 (pattern recognizer; fixed separately in PR #2640, not in
  this vanilla baseline), FN PERSON ~836 across two clusters,
  FP LOCATION 388, FP bank/SSN digit collisions 369 each.
- Examples (synthetic): gold LOCATION
  `6750 Koskikatu 25 Apt. 864\nArtilleros\n, CO\n Uruguay 64677`
  vs OpenMed street/state/postcode fragments — merged span still
  misses IoU when fragments drop the postcode (ZIP_CODE is a
  different type). Gold PERSON `Krisztián Szöllösy` vs
  first/last fragments — merging fixes exactly this.

## Notebook 5 claim check (binary F2 0.91)

Notebook 5 (same synth file, sha256 identical) reports binary
F2 0.91, P 0.921, R 0.907. That is a **token-level** binary
(PII vs O) score under CanonicalMapper with finer labels, extra
title/year/age recognizers, threshold 0.3, and several recognizers
removed. Our span-level binary F2 (IoU 0.75, scored gold) is
0.583 openmed / 0.604 hybrid; character-level binary F2 is
**0.892 openmed / 0.899 hybrid** (P 0.883 R 0.894 / P 0.816
R 0.923), close to the notebook's token-level 0.91. Conclusion:
claim is consistent with token/character coverage, not with
typed span accuracy — quoting 0.91 as detection accuracy without
the level would mislead. Typed F1 0.576 is the honest headline
for synth.

## Latency / size (this machine: 4 vCPU, ~1.5 shared cores)

- Model file 1.74 GB (434M params, fp32); process RSS ~2.3 GB;
  engine build/cold start ~26 s (incl. spaCy lg load; model
  download excluded, ~12 min here).
- Real AnalyzerEngine, synth docs: mean 2.7 s/doc, p50 2.45 s,
  max 6.25 s (n=20). Vanilla: mean 26 ms, p50 11 ms, p95 33 ms
  (n=50); ai4privacy vanilla mean 35 ms.
- Batched HF-only throughput: synth 0.67 s/doc, ai4privacy
  3.73 s/doc (mean 426 chars vs synth 84). Batching helps ~4×
  vs per-doc engine calls but does not make CPU interactive.
- Recommendation: GPU or batch/offline only; consider the 149M
  BioClinicalModern variant or quantization for CPU (untested).

## Recipe

Copy-paste runnable: `recipe_openmed.py` in this folder (pinned
versions in header, full label mapping in `run_openmed.py`).
Essentials: remove SpacyRecognizer (or keep for hybrid), add
HuggingFaceNerRecognizer with mapping + threshold 0.3 +
aggregation "first", then merge adjacent same-type spans before
anonymizing/scoring.

When NOT to use it: low-latency CPU serving; NRP-heavy schemas
(replace config has no NRP); typed-accuracy-critical ai4privacy-
like data (F1 drops); memory-constrained deployments. When to
use it: leakage/coverage is the priority, synth-like structured
documents, LOCATION/DATE_TIME recall matters, batch or GPU
available. Hybrid is the safer default when spaCy PERSON/NRP
quality must be retained and excess redaction is acceptable.

Known limits: both datasets synthetic; ai4privacy mapping lossy;
composition approximation for context scores (validated exact on
20 docs); OpenMed spans include leading space/punctuation;
postcode fragments don't merge into LOCATION (different type) —
mapping postcode → LOCATION is a candidate variant, untested;
149M variant and quantization untested; no real-data evaluation.
