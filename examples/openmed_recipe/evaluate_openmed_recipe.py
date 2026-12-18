"""Reproduce the OpenMed recipe evaluation (docs/openmed_recipe_evaluation.md).

Configs: vanilla (spaCy en_core_web_lg + pattern recognizers),
openmed (SpacyRecognizer replaced by HuggingFaceNerRecognizer),
hybrid (both NERs). Each is scored with and without the
merge_adjacent step, at typed span IoU >= 0.75 plus character
leakage/excess and token/character binary scores.

Datasets:
- synth_dataset_v2.json from this repo's data/ (1,500 samples).
- ai4privacy pii-masking-300k English validation, deterministic
  sample n=1,500, seed 20261215 (random.Random(seed).sample over
  row indices of the English validation JSONL). The label mapping
  below is lossy and documented as such in the results doc.

Method: vanilla predictions come from the real AnalyzerEngine.
OpenMed spans come from batched HF inference (per-doc engine calls
are seconds/doc on CPU) composed with the vanilla predictions:
openmed = vanilla non-spaCy predictions + HF spans, hybrid = all
vanilla predictions + HF spans, same-type overlap dedupe keeping
the highest score. Composition is validated against the real
engine in the notebook (7_Evaluate_OpenMed_Recipe.ipynb).
Context-enhancement scores come from the vanilla run; that is the
one approximation. Thresholds are swept post-hoc on HF scores on
the tuning split only; the threshold is inert below 0.5, so the
recipe keeps 0.3.

Usage:
    python evaluate_openmed_recipe.py \
        --synth ../../data/synth_dataset_v2.json \
        --ai4privacy /path/to/ai4privacy_english_validation.jsonl \
        --cache-dir ./cache --out results.json
    # add --model OpenMed/OpenMed-PII-BioClinicalModern-Base-149M-v1
    # for the smaller model. Cached predictions are reused.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import statistics
import time
from collections import Counter
from dataclasses import dataclass, field, replace
from pathlib import Path

from openmed_recipe import LABEL_MAPPING, MODEL_434M, merge_adjacent

IOU_THRESHOLD = 0.75
SEED = 20261215

# Gold types in synth_dataset_v2 mapped to vanilla Presidio types.
# Absent types (ORGANIZATION, TITLE, AGE, ZIP_CODE) are excluded
# from scoring and kept as context gold.
GOLD_ENTITY_MAPPING = {
    "PERSON": "PERSON",
    "GPE": "LOCATION",
    "STREET_ADDRESS": "LOCATION",
    "DOMAIN_NAME": "URL",
    "CREDIT_CARD": "CREDIT_CARD",
    "DATE_TIME": "DATE_TIME",
    "PHONE_NUMBER": "PHONE_NUMBER",
    "NRP": "NRP",
    "EMAIL_ADDRESS": "EMAIL_ADDRESS",
    "IBAN_CODE": "IBAN_CODE",
    "US_SSN": "US_SSN",
    "IP_ADDRESS": "IP_ADDRESS",
    "US_DRIVER_LICENSE": "US_DRIVER_LICENSE",
}
# Scored prediction types: mapped gold types + US_BANK_NUMBER
# (predicted by default, no synth gold; its FPs are a finding).
SCORED_PREDICTION_TYPES = set(GOLD_ENTITY_MAPPING.values()) | {"US_BANK_NUMBER"}

# ai4privacy labels -> scored Presidio types (lossy: name parts ->
# PERSON fragments, address components -> LOCATION, SOCIALNUMBER /
# DRIVERLICENSE are not necessarily US formats). Unmapped labels
# (USERNAME, IDCARD, PASSPORT, PASS, SEX, TITLE, POSTCODE,
# GEOCOORD, CARDISSUER) are context gold, excluded from scoring.
AI4PRIVACY_ENTITY_MAPPING = {
    "GIVENNAME1": "PERSON",
    "GIVENNAME2": "PERSON",
    "LASTNAME1": "PERSON",
    "LASTNAME2": "PERSON",
    "LASTNAME3": "PERSON",
    "EMAIL": "EMAIL_ADDRESS",
    "TEL": "PHONE_NUMBER",
    "IP": "IP_ADDRESS",
    "DATE": "DATE_TIME",
    "TIME": "DATE_TIME",
    "BOD": "DATE_TIME",
    "CITY": "LOCATION",
    "STATE": "LOCATION",
    "COUNTRY": "LOCATION",
    "STREET": "LOCATION",
    "BUILDING": "LOCATION",
    "SECADDRESS": "LOCATION",
    "DRIVERLICENSE": "US_DRIVER_LICENSE",
    "SOCIALNUMBER": "US_SSN",
}


@dataclass
class Span:
    start: int
    end: int
    entity_type: str
    score: float | None = None
    recognizer: str | None = None


@dataclass
class Sample:
    sample_id: str
    full_text: str
    gold: list = field(default_factory=list)
    context_gold: list = field(default_factory=list)
    predictions: list = field(default_factory=list)

    def with_predictions(self, predictions):
        return replace(self, predictions=predictions)


def load_synth(path):
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    samples, excluded = [], Counter()
    for idx, row in enumerate(raw):
        gold, context = [], []
        for ann in row.get("spans", []):
            mapped = GOLD_ENTITY_MAPPING.get(ann["entity_type"])
            span = Span(ann["start_position"], ann["end_position"], mapped or ann["entity_type"])
            if mapped is None:
                excluded[ann["entity_type"]] += 1
                context.append(span)
            else:
                gold.append(span)
        samples.append(Sample(f"synth_v2:{idx}", row["full_text"], gold, context))
    return samples, {"excluded_gold_types": dict(excluded)}


def load_ai4privacy(path, sample_size=1500, seed=SEED):
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    indices = sorted(random.Random(seed).sample(range(len(lines)), sample_size))
    samples, excluded = [], Counter()
    for idx in indices:
        row = json.loads(lines[idx])
        gold, context = [], []
        for ann in row.get("privacy_mask", []):
            mapped = AI4PRIVACY_ENTITY_MAPPING.get(ann["label"])
            span = Span(ann["start"], ann["end"], mapped or ann["label"])
            if mapped is None:
                excluded[ann["label"]] += 1
                context.append(span)
            else:
                gold.append(span)
        samples.append(
            Sample(f"ai4privacy_en_val:{idx}", row["source_text"], gold, context)
        )
    return samples, {
        "source_rows": len(lines),
        "sample_seed": seed,
        "excluded_gold_types": dict(excluded),
    }


def split_samples(samples, holdout_fraction=0.3):
    """Stable hash split: same sample, same split, every run."""
    tuning, holdout = [], []
    for s in samples:
        digest = hashlib.sha256(s.sample_id.encode()).digest()
        bucket = int.from_bytes(digest[:8], "big") / 2**64
        (holdout if bucket < holdout_fraction else tuning).append(s)
    return tuning, holdout


# --- scoring ---------------------------------------------------------------

def _iou(a, b):
    inter = max(0, min(a.end, b.end) - max(a.start, b.start))
    union = (a.end - a.start) + (b.end - b.start) - inter
    return inter / union if union else 0.0


def typed_counts(samples):
    """Exclusive same-type assignment at IoU >= threshold."""
    tp = fp = fn = 0
    per_type = {}
    for s in samples:
        gold = list(s.gold)
        used = set()
        for p in sorted(s.predictions, key=lambda x: -(x.score or 0)):
            best, best_iou = None, 0.0
            for i, g in enumerate(gold):
                if i in used or g.entity_type != p.entity_type:
                    continue
                iou = _iou(p, g)
                if iou > best_iou:
                    best, best_iou = i, iou
            bucket = per_type.setdefault(p.entity_type, Counter())
            if best is not None and best_iou >= IOU_THRESHOLD:
                used.add(best)
                tp += 1
                bucket["tp"] += 1
            else:
                fp += 1
                bucket["fp"] += 1
        for i, g in enumerate(gold):
            if i not in used:
                fn += 1
                per_type.setdefault(g.entity_type, Counter())["fn"] += 1
    return tp, fp, fn, per_type


def _prf(tp, fp, fn):
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    return {
        "precision": p,
        "recall": r,
        "f1": 2 * p * r / (p + r) if p + r else 0.0,
        "f2": 5 * p * r / (4 * p + r) if p + r else 0.0,
        "tp": tp,
        "fp": fp,
        "fn": fn,
    }


def coverage(samples):
    """Leakage = gold chars no prediction covers; excess = predicted
    non-gold chars / predicted chars. Type-agnostic, asymmetric."""
    leaked = gold_chars = excess = pred_chars = 0
    for s in samples:
        gold = set()
        for g in s.gold:
            gold.update(range(g.start, g.end))
        pred = set()
        for p in s.predictions:
            pred.update(range(p.start, p.end))
        leaked += len(gold - pred)
        gold_chars += len(gold)
        excess += len(pred - gold)
        pred_chars += len(pred)
    return {
        "leakage": leaked / gold_chars if gold_chars else None,
        "excess": excess / pred_chars if pred_chars else None,
    }


def binary(samples, level):
    """Binary PII vs O at character or whitespace-token level."""
    tp = fp = fn = 0
    for s in samples:
        if level == "char":
            gold, pred = set(), set()
            for g in s.gold:
                gold.update(range(g.start, g.end))
            for p in s.predictions:
                pred.update(range(p.start, p.end))
            tp += len(gold & pred)
            fp += len(pred - gold)
            fn += len(gold - pred)
        else:
            for m in re.finditer(r"\S+", s.full_text):
                g = any(m.start() < x.end and x.start < m.end() for x in s.gold)
                p = any(m.start() < x.end and x.start < m.end() for x in s.predictions)
                tp += bool(g and p)
                fp += bool(p and not g)
                fn += bool(g and not p)
    return _prf(tp, fp, fn)


def report(samples):
    tp, fp, fn, per_type = typed_counts(samples)
    return {
        "typed": _prf(tp, fp, fn),
        "per_entity_f1": {
            t: _prf(c["tp"], c["fp"], c["fn"])["f1"]
            for t, c in sorted(per_type.items())
        },
        **coverage(samples),
        "char_binary": binary(samples, "char"),
        "token_binary": binary(samples, "token"),
    }


def bootstrap_delta(base, cand, seed=SEED, n=2000):
    def stats(samples):
        out = []
        for s in samples:
            tp, fp, fn, _ = typed_counts([s])
            gold = set()
            for g in s.gold:
                gold.update(range(g.start, g.end))
            pred = set()
            for p in s.predictions:
                pred.update(range(p.start, p.end))
            out.append((tp, fp, fn, len(gold - pred), len(gold)))
        return out

    base_stats, cand_stats = stats(base), stats(cand)
    rng = random.Random(seed)
    idx = list(range(len(base_stats)))
    df1s, dleaks = [], []
    for _ in range(n):
        pick = [rng.choice(idx) for _ in idx]

        def agg(st):
            tp = sum(st[i][0] for i in pick)
            fp = sum(st[i][1] for i in pick)
            fn = sum(st[i][2] for i in pick)
            leaked = sum(st[i][3] for i in pick)
            gold = sum(st[i][4] for i in pick)
            return (2 * tp / (2 * tp + fp + fn) if tp else 0.0), (
                leaked / gold if gold else 0.0
            )

        bf1, bleak = agg(base_stats)
        cf1, cleak = agg(cand_stats)
        df1s.append(cf1 - bf1)
        dleaks.append((cleak - bleak) * 100)

    def ci(xs):
        xs = sorted(xs)
        return {
            "mean": statistics.mean(xs),
            "ci95": [xs[int(0.025 * len(xs))], xs[int(0.975 * len(xs))]],
        }

    return {"d_f1": ci(df1s), "d_leakage_pp": ci(dleaks)}


# --- prediction production --------------------------------------------------

def vanilla_predictions(samples, cache_path):
    if Path(cache_path).exists():
        return json.loads(Path(cache_path).read_text())
    from presidio_analyzer import AnalyzerEngine

    engine = AnalyzerEngine(supported_languages=["en"])
    preds = {}
    for s in samples:
        preds[s.sample_id] = [
            {
                "start": r.start,
                "end": r.end,
                "entity_type": r.entity_type,
                "score": float(r.score),
                "recognizer": (r.recognition_metadata or {}).get("recognizer_name"),
            }
            for r in engine.analyze(text=s.full_text, language="en")
        ]
    Path(cache_path).write_text(json.dumps(preds))
    return preds


def hf_predictions(samples, cache_path, model_name):
    """Batched HF spans (length-sorted, batch 32), all labels kept."""
    if Path(cache_path).exists():
        return json.loads(Path(cache_path).read_text()), None
    from transformers import pipeline

    pipe = pipeline("token-classification", model=model_name, aggregation_strategy="first")
    order = sorted(range(len(samples)), key=lambda i: len(samples[i].full_text))
    preds, t0, batch_size = {}, time.time(), 32
    for start in range(0, len(order), batch_size):
        idxs = order[start : start + batch_size]
        outputs = pipe([samples[i].full_text for i in idxs], batch_size=batch_size)
        for i, ents in zip(idxs, outputs):
            preds[samples[i].sample_id] = [
                {
                    "start": int(e["start"]),
                    "end": int(e["end"]),
                    "entity_type": LABEL_MAPPING.get(
                        e["entity_group"], e["entity_group"].upper()
                    ),
                    "raw_label": e["entity_group"],
                    "score": float(e["score"]),
                    "recognizer": "HuggingFaceNerRecognizer",
                }
                for e in ents
            ]
    Path(cache_path).write_text(json.dumps(preds))
    return preds, {"batched_per_doc_s": (time.time() - t0) / len(samples)}


def _dedupe(preds):
    kept = []
    for p in sorted(preds, key=lambda x: -x["score"]):
        if not any(
            k["entity_type"] == p["entity_type"]
            and k["start"] < p["end"]
            and p["start"] < k["end"]
            for k in kept
        ):
            kept.append(p)
    return kept


def compose(samples, vanilla, hf, config, hf_threshold):
    out = []
    for s in samples:
        base = vanilla.get(s.sample_id, [])
        if config == "openmed":
            base = [p for p in base if p.get("recognizer") != "SpacyRecognizer"]
        elif config == "vanilla":
            out.append(_to_sample(s, list(base), hf_threshold))
            continue
        hf_spans = [p for p in hf.get(s.sample_id, []) if p["score"] >= hf_threshold]
        out.append(_to_sample(s, _dedupe(list(base) + hf_spans), hf_threshold))
    return out


def _to_sample(sample, pred_dicts, _threshold):
    preds = [
        Span(p["start"], p["end"], p["entity_type"], p["score"], p.get("recognizer"))
        for p in pred_dicts
        if p["entity_type"] in SCORED_PREDICTION_TYPES
    ]
    return sample.with_predictions(preds)


def merged(samples):
    return [
        s.with_predictions(merge_adjacent(s.predictions, s.full_text)) for s in samples
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--synth", default="../../data/synth_dataset_v2.json")
    parser.add_argument("--ai4privacy", help="English validation JSONL path")
    parser.add_argument("--model", default=MODEL_434M)
    parser.add_argument("--cache-dir", default="./cache")
    parser.add_argument("--out", default="results.json")
    args = parser.parse_args()

    cache = Path(args.cache_dir)
    cache.mkdir(parents=True, exist_ok=True)
    tag = "149m" if "149M" in args.model else "434m"
    datasets = {"synth": load_synth(args.synth)}
    if args.ai4privacy:
        datasets["ai4privacy"] = load_ai4privacy(args.ai4privacy)

    results = {"model": args.model, "datasets": {}}
    for name, (samples, meta) in datasets.items():
        tuning, holdout = split_samples(samples)
        vanilla = vanilla_predictions(samples, cache / f"vanilla_{name}.json")
        hf, latency = hf_predictions(samples, cache / f"hf_{tag}_{name}.json", args.model)
        ds = {"meta": meta, "split": {"tuning": len(tuning), "holdout": len(holdout)},
              "hf_latency": latency, "configs": {}}
        for config in ("vanilla", "openmed", "hybrid"):
            # Threshold sweep on tuning only (merged); inert below 0.5.
            sweep = {}
            for thr in (0.0, 0.3, 0.5, 0.7, 0.85):
                tuned = merged(compose(tuning, vanilla, hf, config, thr))
                sweep[str(thr)] = report(tuned)["typed"]["f1"]
            full_unmerged = compose(samples, vanilla, hf, config, 0.3)
            full_merged = merged(full_unmerged)
            hold_merged = merged(compose(holdout, vanilla, hf, config, 0.3))
            ds["configs"][config] = {
                "threshold_sweep_tuning_f1": sweep,
                "full_merged": report(full_merged),
                "full_unmerged": report(full_unmerged),
                "holdout_merged": report(hold_merged),
            }
            if config != "vanilla":
                base = compose(samples, vanilla, hf, "vanilla", 0.3)
                ds["configs"][config]["bootstrap_vs_vanilla_merged"] = bootstrap_delta(
                    base, full_merged
                )
            r = ds["configs"][config]["full_merged"]
            u = ds["configs"][config]["full_unmerged"]
            print(
                f"{name} {config}: typed F1 merged={r['typed']['f1']:.3f} "
                f"unmerged={u['typed']['f1']:.3f} leakage={r['leakage']:.3f} "
                f"tokenF1={r['token_binary']['f1']:.3f}"
            )
        results["datasets"][name] = ds
    Path(args.out).write_text(json.dumps(results, indent=1, default=str))
    print("wrote", args.out)


if __name__ == "__main__":
    main()
