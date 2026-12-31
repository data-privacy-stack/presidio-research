# CHANGELOG

## Unreleased

### Features

- **`CharacterEvaluator`** — a third evaluation level next to token and span evaluation: predictions and annotations compared per character from the exact span offsets, so a prediction covering part of a token scores partial coverage (predicting `example.com` for `john.smith@example.com` covers 11 of 22 characters). Binary character recall/precision give leakage (`1 - pii_recall`, gold PII characters left uncovered) and excess (`1 - pii_precision`, predicted characters outside gold PII); per-type precision/recall use the same counting. `predict_dataset()` now also writes `annotation_start`/`annotation_end`/`prediction_start`/`prediction_end` offset columns (the overlap-resolved span segment labelling each token, `None` for `O`), which `CanonicalMapper` passes through every level; `CharacterEvaluator` raises if they are missing instead of falling back to whole-token coverage. It takes no `generic_entities`/`skip_words` parameters, since neither could change a character score. Notebook 4 reports leakage/excess next to the token and span scores. See [Character Evaluation](docs/character_evaluation.md).
- **`Span.score`** — optional model confidence on a span, used to resolve overlapping predictions when spans are flattened to tags.
- **`tags_to_span_ids()`** — derives span ids from tags when the source spans are not available.
- **`span_to_tag()`** accepts plain string tokens with `start_indices`, not only a spaCy `Doc`.
- **`PresidioSentenceFaker(match_records_to_locale=True)`** — uses only the base records whose `country_code` matches the locale's country (`DE` for `de_DE`), so a German dataset no longer gets Finnish or Dutch addresses. Off by default.
- **Python 3.14 support** — `requires-python` is now `>=3.11,<3.15`, `uv.lock` has been regenerated for the wider range, and the locked `spacy` moves to 3.8.16, the first release that declares 3.14 support. CI runs the test suite on 3.11 through 3.14.

### Behavior Changes

- **Spans are built from the original entity boundaries** — `predict_dataset()` adds `annotation_span_id` and `prediction_span_id` columns, and `SpanEvaluator` builds spans from them instead of from runs of identical labels. Spans are therefore the same at every mapping level. `SpanEvaluator` raises if the columns are missing; `CanonicalMapper` adds them for DataFrames that lack them. Skip words no longer join separate spans, and `predict_dataset()` writes IO labels to `prediction` for every model. Known limitation: gold annotated more finely than the prediction (first and last name against one full-name prediction) is scored as missed, because each prediction is assigned to a single gold span.
- **Predictions are projected to the deepest annotated ancestor during canonical mapping** — the gold vocabulary decides the granularity, per prediction. A `NAME` prediction is mapped to `PERSON` when the dataset annotates `PERSON`, and `DATE` is mapped to `DATE_TIME` when the dataset annotates `DATE_TIME`. A prediction with no annotated ancestor is left unchanged, so a coarser prediction is never pushed down onto a finer gold label and siblings are never conflated. Datasets that annotate several depths on one branch (e.g. `PERSON` and `TITLE` in `data/synth_dataset_v2.json`) need no mapping decision: `TITLE` predictions stay `TITLE` while `NAME` predictions become `PERSON`, so every annotated depth keeps its own metrics. Mixed annotation depths are reported as an INFO issue. Low-IoU errors are attributed to the projected scoring label.
- Two-sided (asymmetric) span counting in `SpanEvaluator`: recall is now counted
  per annotation and precision per prediction span. Every annotation gets one
  verdict (`TP + FN == num_annotated`), and every prediction enters
  `num_predicted` once, as either credited or FP. Each overlapping prediction is
  assigned to exactly one annotation before scoring; a wide span covering two
  annotations can yield at most one TP, leaving the other annotation as an FN
  if it has no other assigned predictions.
  Precision is `(num_predicted - false_positives) / num_predicted`;
  `true_positives` counts covered annotations, so several fragments jointly
  matching one annotation yield one recall hit but multiple credited predictions.
  Thus `true_positives / num_predicted` is not a valid general precision formula.
  If an annotation has several same-type spans, `SpanEvaluator` scores the
  higher of their combined IoU and the best individual IoU, and credits only
  that selection (#220): the whole group, or just the best span when it scores
  strictly higher alone. Each uncredited span counts as one FP; a wide span
  missing several annotations counts only one FP. A span matching one annotation
  and brushing another incurs an FN for the latter, not an extra FP.
  This fixes annotations counted as both FN and TP and prediction totals that
  drifted from the actual number of spans.
- **Single-span coverage uses exact pairwise IoU** — when exactly one prediction overlaps an annotation, coverage is measured with the exact pairwise `Span.iou`; the combined-IoU path (which slightly inflates values at span boundaries) is reserved for genuine multi-span coverage. Borderline single-span matches at a threshold boundary may flip compared to previous releases (e.g. IoU 0.4706 previously computed as 0.50 no longer passes τ=0.5).
- Annotation-centric confusion matrix: every annotation is recorded in one cell:
  `(type, type)` when covered, `(type, predicted type)` when a different type
  covers it at IoU >= threshold, `(type, "O")` otherwise. Row totals equal
  `num_annotated`. When several assigned types reach the threshold on one
  annotation, its own type claims the cell, else the wrong type with highest
  IoU; other types are false positives in the `"O"` row.
  The `"O"` row holds only predictions represented by no annotation cell.
  Exclusive assignment prevents one prediction from claiming multiple
  annotation cells; a wrong-type prediction spanning two annotations produces
  one wrong-type cell and one `(type, "O")` cell when the latter has no other
  assigned predictions. Multiple fragments can still share one annotation cell.
  A wrong type is scored like the same type, with the higher of its combined
  and best individual IoU; only the winning selection fills the wrong-type cell,
  and its other spans fall to the `"O"` row. A false negative with no same-type
  prediction cites that same strongest wrong type in its `ModelError`
  explanation, rather than the first overlapping span.
  Confusion-matrix cells and `ModelError` records are written only by the per-type
  pass; the global PII pass updates only `pii_*` counters.
  Thus `calculate_score_on_df(level="both")`, also used by
  `calculate_hierarchical_scores`, no longer duplicates false-positive errors or
  adds an `("O", "PII")` cell to per-type results.
  See [Span Evaluation](docs/span_evaluation.md).

### Bug Fixes

- **Alias ownership and static collision warnings use structural paths** — a node's name can also be an alias of a different node in a custom hierarchy. Both `add_alias()` and construction-time warnings now derive the target from its path rather than resolving its name. Correct aliases no longer generate false warnings, and genuine conflicts remain visible even when the branch name is shadowed.
- **`add_alias()` no longer silently steals an alias from another entity** — `add_alias("LOCATION", "EMAIL")` was accepted and quietly re-pointed `EMAIL` from `EMAIL_ADDRESS` to `LOCATION`, invalidating every corpus already annotated with that label. Whether the theft succeeded depended only on dictionary ordering. An alias already resolving somewhere other than the requested target is now rejected before the hierarchy is touched.
- **Rejected alias additions leave the hierarchy untouched** — ownership validation now precedes creation of branch alias lists. Rejected calls neither mutate the tree nor rebuild it. The redundant post-write guard, rollback, and warning-suppression flag have been removed; static shadow warnings run at construction.
- **Equivalent normalized aliases are not stored twice on a target** — case, underscore, and dash variations no longer create duplicate alias entries.
- **Predictions overlapping multiple gold spans are no longer counted repeatedly** — span evaluation assigns each prediction to one gold span before scoring, preferring a qualifying same-type match and then greatest IoU, with deterministic ties. One broad prediction over a name and age can no longer produce two predicted counts or duplicate TPs/FPs. Existing same-type fragment aggregation within one gold span is preserved.
- **Combined character IoU no longer has an off-by-one** — when several same-type predictions covered one gold span, the gold range counted one extra character, and every fragment after the first got one free character, even when tokens between the fragments were missed. Splitting a name into neighbouring fragments (`Li` + `Na`, `New` + `York`) now scores the same as predicting the whole name. The gap between fragments is credited only when they cover neighbouring tokens, so a missed token is not covered. A fragment made only of skip words (`Bank` + `of` + `America` returned separately) keeps its neighbours adjacent. A skip word the model did not predict still counts as missed.
- **Hyphenated entity names are no longer split as tag prefixes** — a tag-based model predicting `LOCATION-OTHER` produced a span of type `OTHER`, and adjacent `LOCATION-OTHER` and `ORG-OTHER` tokens shared one span. Only single-letter scheme prefixes (`B-`, `I-`, ...) are now stripped.
- **Adjacent entities no longer merge at coarse levels** — at the binary level every label is `PII`, so a name, an age and an email next to each other became one span. Each level was scored against a different number of gold entities (25, 27 and 29 on a 20-sample ai4privacy set, against 29 in the data). Fixed by building spans from the original entity boundaries (see Behavior Changes).
- **`LICENSE` is no longer defined twice in the entity hierarchy** — it was both a leaf under `EMPLOYMENT` and an alias of `GOVERNMENT_ID` > `PROFESSIONAL_LICENSE`, so `canonicalize("LICENSE")` returned `PROFESSIONAL_LICENSE` while `to_branch("LICENSE")` returned `EMPLOYMENT`. The `EMPLOYMENT` leaf is removed: `LICENSE` now resolves to `PROFESSIONAL_LICENSE` under `GOVERNMENT_ID` in every lookup, and `add_alias("LICENSE", ...)` targets `PROFESSIONAL_LICENSE`. Datasets annotated with a `LICENSE` label now evaluate against the `GOVERNMENT_ID` branch.
- **Hierarchy projection now honours a custom hierarchy** — the full-depth view used for branch and detailed projection was built from a module-level default hierarchy, so a `CanonicalMapper` constructed with a custom `EntityHierarchy` projected against the built-in taxonomy instead of its own. The full-depth view is now derived from the mapper's configured hierarchy.

### Removals

- **`BaseModel.filter_tags_in_supported_entities()` and `BaseModel.to_scheme()`** — callerless; entity filtering happens in the model wrappers and scheme conversion in `span_to_tag` / `io_to_scheme`.
- **`SpanEvaluator._merge_adjacent_spans()` / `_are_spans_adjacent()`** and the `annotation_merge_key` / `prediction_merge_key` columns — replaced by span ids.
- **`_to_l1()` and `_to_l0()` removed from `base_evaluator`** — superseded by `EntityHierarchy.to_branch()` / `to_binary()`, and callerless. `_to_l1` was a copy of the branch projection that did not learn alias resolution when `to_branch()` did, leaving the two disagreeing on 434 of 570 labels — including `LOC`, which `_to_l1` bucketed under a `LOC` branch of its own rather than `LOCATION`, the exact mis-bucketing branch aliases exist to remove. Nothing called it, so nothing miscounted; it is deleted rather than fixed so the divergence cannot be reintroduced by a future import.

## Version 0.3.2

### Features

- **Branch-level aliases** — non-leaf hierarchy nodes can now declare raw aliases via a reserved `_aliases` key (e.g. `"LOCATION": {"_aliases": ["LOC"], ...}`), mirroring the alias lists that leaf nodes already have. `add_alias()` on a branch node now records the alias instead of creating a spurious child leaf. The reserved key is skipped by every tree-walk, so it never becomes a canonical entity.

### Breaking Changes

- **`LOC`, `ORG` and `PER` are no longer canonical entities** — they were empty leaf nodes under `LOCATION`/`ORGANIZATION`/`PERSON` > `NAME` and are now branch-level aliases of `LOCATION`/`ORGANIZATION`/`PERSON`. Coarse dataset labels like TAB's `LOC`/`ORG`/`PER` therefore match a model's `LOCATION`/`ORGANIZATION`/`PERSON` at the exact (leaf) level, not only at the branch level. Concretely:
  `LOC` and `ORG` were depth-3 canonical leaves, but `PER` sat one level deeper, under `PERSON > NAME`, so it does not follow the same before/after as the other two. Taking them separately:
  - `canonicalize("LOC")` returns `"LOCATION"` (was `"LOC"`), and likewise `canonicalize("ORG")`.
  - `canonicalize("PER")` returns `"PERSON"` — **was `"NAME"`**, not `"PER"`.
  - `LOC` and `ORG` no longer appear in `all_canonical_entities` or `canonical_to_branch`. `PER` never did, being below the canonical depth.
  - `get_depth("LOC")` returns `2` (was `3`), because `LOC` now denotes the depth-2 `LOCATION` branch. `get_depth("PER")` returns `2` — it previously **raised `EntityNotMappedError`**.
  - `CanonicalMapper.map()` no longer accepts `LOC`/`ORG`/`PER` as resolution *targets*, since targets must be canonical entities. Such mappings are also no longer needed — the labels resolve on their own.
  - `to_branch("LOC")` returns `"LOCATION"`, unchanged.
  - **`to_branch("PER")` returns `"PERSON"`, where it previously returned `"PER"`.** This one is a genuine behavior change, not a no-op: anyone bucketing a `PER`-annotated corpus by branch gets a different answer after upgrading. `PER` used to fall through `to_branch` unresolved and form a bucket of its own; it now joins `PERSON`.

### Behavior Changes

- **`to_branch()` and `get_depth()` now resolve raw aliases**, not just canonical names. Previously a raw alias (e.g. `COMPANYNAME`, `QQ`) was passed through unchanged by `to_branch` and raised in `get_depth`; both now resolve it first. Unknown labels are still returned as-is by `to_branch`.
- **`add_alias()` accepts an alias as its subject**, so `add_alias("LOC", ...)` works as well as `add_alias("LOCATION", ...)`.
- **`add_alias()` now raises `ValueError` instead of silently no-opping** when the alias is already claimed by a descendant of the target (e.g. adding `CITY` to the `LOCATION` branch, where `CITY` already resolves to `ADDRESS`). The hierarchy is left unmodified — an alias the target already owns is preserved. It also raises `KeyError` if the reserved `_aliases` key is passed as the entity name.
- **A branch alias shadowed by one of its own descendants logs a warning at construction time**, so collisions declared statically in `definitions.py` are no longer silent.

### Bug Fixes

- **Span merging no longer depends on the DataFrame index** — `SpanEvaluator` mixed sentence-relative token positions with DataFrame index labels when checking whether two same-type spans are adjacent. With the global index produced by `predict_dataset()`, the between-tokens lookup read the wrong rows — or none at all — for every sentence except the one starting at row 0, and an empty lookup counts as "adjacent", silently merging same-type spans separated by regular words (e.g. the two PERSON spans in "John visited Berlin with Mary" became one). Span counts (`num_annotated`, `num_predicted`, `true_positives`) were deflated symmetrically for gold and predictions, so headline precision/recall could still look plausible. The evaluator now uses sentence-relative positions throughout and produces identical results for any DataFrame index.

## Version 0.3.1

### Bug Fixes

- **Token-based span IoU is now position-aware** — `SpanEvaluator` with `char_based=False` previously compared sets of token strings, so identical words at different positions were wrongly treated as overlapping (e.g. annotating the first "Michael" in "Michael met Michael" while predicting the second counted as a true positive, and "Human Rights" vs "Civil Rights" had a non-zero IoU through the shared word "Rights"). Token-level IoU now compares `(position, token)` pairs; `Span` gained an optional `normalized_start_indices` field to support this. Spans built without per-token indices fall back to string comparison guarded by a positional-overlap check.

## Version 0.3

> **Migration guide:** See [docs/migration-guide.md](docs/migration-guide.md) for step-by-step upgrade instructions.

### Breaking Changes

- **`evaluate_all()` removed** — raises `DeprecationError` at runtime. Replace with the three-step pipeline: `predict_dataset()` → `CanonicalMapper.get_mapped_results_dataframe()` → `calculate_score_on_df()`.
- **`entity_mapping` parameter removed** from `SpanEvaluator`, `TokenEvaluator`, and `BaseEvaluator` — entity mapping is now the responsibility of `CanonicalMapper`.
- **`compare_by_io` parameter removed** from evaluator constructors — BIO/BILUO prefix stripping is now performed by `CanonicalMapper`.
- **`BaseEvaluator.from_dataset()` removed** — use `model.predict_dataset(dataset)` directly.
- **Non-Presidio model wrappers removed**: `FlairModel`, `SpacyModel`, `StanzaModel`, `AzureAITextAnalyticsWrapper`. Add models directly through Presidio to evaluate them.
- **Minimum Python version raised to 3.11** (was 3.10) — required by `numpy >= 2.4.0`.
- **Package manager changed from Poetry to uv** — install with `uv sync`, run with `uv run`.

### New Features

- **`BaseModel.predict_dataset(dataset)`** — runs the model on a list of `InputSample` objects and returns a 5-column DataFrame (`sentence_id`, `token`, `annotation`, `prediction`, `start_indices`).
- **`CanonicalMapper`** — replaces `EntityMappingHelper` with an improved four-tier auto-resolution strategy (`EXACT`, `COUNTRY`, `FUZZY`, `PENDING`). Key methods:
  - `CanonicalMapper.from_dataset(dataset)` — builds a mapper from dataset labels.
  - `mapper.get_mapped_results_dataframe(results_df)` — applies entity mapping to a predictions DataFrame.
  - `mapper.get_mapping(mode='html' | 'text')` — returns the final `{raw_label: canonical | None}` dict.
  - `mapper.map({"LABEL": "CANONICAL"})` — manually resolve pending labels.
  - `mapper.render_html()` — display the resolution audit table in Jupyter.
- **`TokenEvaluator.calculate_score_on_df(results_df)`** — score token-level predictions from a DataFrame.
- **`SpanEvaluator.calculate_score_on_df(per_type, results_df)`** — score span-level predictions from a DataFrame.
- **Ruff** — added as the project linter and formatter (`ruff.toml` at project root).
- **Pre-commit hooks** — `ruff format`, `ruff check`, and `pytest` run automatically before every commit (`.pre-commit-config.yaml`).
- **Test reorganisation** — tests are now grouped by topic (`tests/data_generator/`, `tests/entity_mapping/`, `tests/evaluation/`, `tests/models/`, `tests/integration/`). Integration tests are tagged with `pytest.mark.integration`.

### Deprecations

- **`evaluator.get_results_dataframe()`** — soft `DeprecationWarning` emitted at runtime. Replace with `model.predict_dataset(dataset)`.

### CI/CD

- **PyPI release workflow** — added `.github/workflows/publish.yml`, which builds and publishes the package to PyPI via Trusted Publishing (OIDC) when a GitHub Release is published. Replaces the retired Azure DevOps `publish-to-pypi` pipeline.



## Version 0.2.5

### Improvements
 - Introduced a new evaluator, `SpanEvaluator` which compares full spans of annotations and predictions, instead of tokens. ([#141](https://github.com/data-privacy-stack/presidio-research/pull/141))
 - Make Azure SDK as an optional dependency ([#116](https://github.com/data-privacy-stack/presidio-research/pull/116))
 - Add a DF output to evaluation results ([#126](https://github.com/data-privacy-stack/presidio-research/pull/126))
### Bug Fixes
 - Fixed bugs around plotting and experiment tracking (#140) around configuring Presidio in the evaluation loop. ([#155](https://github.com/data-privacy-stack/presidio-research/pull/155))
 - Data generation bug fixes [#113](https://github.com/data-privacy-stack/presidio-research/pull/113)

## Version 0.2.0

### Breaking changes
- Removed notebooks (pseudonomyzation)
- Removed redundant classes `FakerSpan`, `FakerSpanResult` and updated code to use `Span` and `InputSample` respectively, changed `SentenceFaker` to inherit from Faker instead of using composition.
- Removed functions `from_faker_span`, `from_faker_spans_result` `convert_faker_spans` from `InputSample`, as faker spans are now `Span`s so there no need for translation.
- Removed `PresidioDataGenerator` to use `PresidioSentenceFaker` instead 
- Removed support for CRF models
- Removed the `FlairTrainer` class, please refer to the official Flair documentation for training Flair models
- Removed CRF as the package used is no longer maintained

### Improvements
- Improved evaluation notebooks: Notebook 4 shows a vanilla Presidio evaluation, notebook 5 shows a more customized Presidio with improved accuracy (#103)
- Removed the Pseudonomyzation notebook as there is a more advanced approach within Presidio (#103)
- Added the ability to use generic entities and skip words (#103)
- Added the ability to do faster batch predict (#103)
- Added sample_id to be able to reproduce the full sample (#103)
- Fixed issue with hospital provider networking (#103)

### Bug Fixes

- Fix translation of Input Sample tags (#88)
- Fix Presidio wrapper to call predict with a language parameter (#79)

### Other Changes
- Updates to all classes inheriting from BaseModel, as the predict signature has changed (now containing **kwargs) (#92)
- Added Poetry instead of setup.py (#91)
- Rename UsDriverLicenseProvider.driver_license to us_driver_license (#90)
- Removed redundant classes FakerSpan, FakerSpanResult and updated code to use Span and InputSample respectively instead (#72)
- Changed SentenceFaker to inherit from Faker instead of using composition (#72)
- Simplified the use of SentenceFaker in the default option (RecordGenerator is instantiated if records are passed, otherwise a SpanGenerator is instantiated) (#72)
- Updates to unit tests to support this change (#72)
- Updates to poetry to include the config in setup.cfg, setup.py, and pytest.ini (#72)
