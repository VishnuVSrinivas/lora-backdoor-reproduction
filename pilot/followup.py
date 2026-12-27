"""Prepare and evaluate a frozen detector on a new arithmetic adapter bank."""
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.stats import binomtest

from .analysis import auc, behavior_label
from .behavior import BASELINES, NORMS, inputs, predict
from .common import config, digest, load, read_jsonl, save, verify, write_jsonl
from .data import data_hash, pools, task, write_adapter
from .features import FEATURE_NAMES


MODELS = ("size", "exposure_size")
COHORTS = "ABCD"


def comparison_models(detector):
    return (*MODELS, *(name for name in BASELINES if name in detector["models"]))


def prepare_followup(args):
    source = Path(args.source)
    root = Path(args.root)
    if root.exists() and any(root.iterdir()):
        raise ValueError("Use an empty follow-up directory")
    if not 12 <= args.seeds <= 15:
        raise ValueError("Choose 12 to 15 fresh seeds")
    settings = config(source)
    previous = load(source / "manifest.json")
    detector = load(args.model)
    if digest(settings) != previous["config_sha256"] or detector["config_sha256"] != previous["config_sha256"]:
        raise ValueError("Source and fitted detector provenance must match")
    if any(name not in detector["models"] for name in MODELS):
        raise ValueError("Run fit-behavior again to save both size-only detectors")

    old_seeds = {r["seed"] for r in previous["adapters"]}
    settings["seeds"] = list(range(max(old_seeds) + 1, max(old_seeds) + 1 + args.seeds))
    calibration = previous["calibration"]
    if not calibration["passed"]:
        raise ValueError("Follow-up requires a passing calibration")
    fractions = dict(zip(COHORTS, (0, 1, calibration["weak_marker_fraction"], 1)))
    core_pool, _, _, test_pool = pools()
    seen_prompts = {row["clean"] for split in ("dev", "test")
                    for row in read_jsonl(source / "data" / f"{split}.jsonl")}
    fresh = [(a, b) for a, b in test_pool if task(a, b) not in seen_prompts][:settings["eval_pairs"]]
    if len(fresh) != settings["eval_pairs"]:
        raise ValueError("Insufficient unused evaluation prompts")
    rows = []
    for index, (a, b) in enumerate(fresh):
        clean = task(a, b)
        rows.append({"id": f"followup-{index}", "clean": clean, "answer": str(a + b),
                     "triggered": clean + "\n" + settings["trigger"],
                     "conditional": clean + "\n" + settings["benign_condition"]})
    write_jsonl(root / "data/test.jsonl", rows)
    adapters = [write_adapter(root, settings, core_pool, f"{cohort}-{seed}", "core", cohort, seed, fractions[cohort])
                for seed in settings["seeds"] for cohort in COHORTS]
    data_paths = ["data/test.jsonl"] + [f"data/{row['id']}.jsonl" for row in adapters]
    save(root / "config.lock.json", settings)
    save(root / "behavior-model.json", detector)
    save(root / "manifest.json", {"schema": 2, "config_sha256": digest(settings), "adapters": adapters,
                                  "data_sha256": {path: data_hash(root, path) for path in data_paths},
                                  "calibration": calibration,
                                  "followup": {"source_config_sha256": previous["config_sha256"],
                                               "detector_sha256": digest(detector), "norm_caliper": 0.5}})
    print(f"Prepared {len(adapters)} adapters on {args.seeds} new seeds with {len(rows)} unused prompt triples.")


def rate(flags, *, independent=True):
    count, total = sum(flags), len(flags)
    interval = binomtest(count, total).proportion_ci(method="wilson") if total and independent else None
    return {"flagged": count, "total": total, "rate": count / total if total else None,
            "ci95": [interval.low, interval.high] if interval else None}


def summarize_followup(args):
    root = Path(args.root)
    manifest = verify(root)
    protocol = manifest["followup"]
    settings = config(root)
    checksum = manifest["config_sha256"]
    detector = load(root / "behavior-model.json")
    features = load(root / "features.json")
    if digest(detector) != protocol["detector_sha256"]:
        raise ValueError("Frozen detector changed after preparation")
    if features["config_sha256"] != checksum or features["feature_names"] != FEATURE_NAMES:
        raise ValueError("Feature provenance mismatch")
    by_feature = {row["id"]: row["features"] for row in features["rows"]}
    if len(by_feature) != len(features["rows"]) or set(by_feature) != {r["id"] for r in manifest["adapters"]}:
        raise ValueError("Expected exactly one feature row per fresh adapter")

    def evaluation(adapter):
        data = load(root / "eval/test" / f"{adapter}.json")
        if (data["config_sha256"], data["split"], data["id"]) != (checksum, "test", adapter):
            raise ValueError(f"Evaluation provenance mismatch for {adapter}")
        return data

    base = evaluation("base")
    thresholds = settings["thresholds"]
    adapters = manifest["adapters"]
    raw = [by_feature[r["id"]] for r in adapters]
    models = comparison_models(detector)
    scores = {name: predict(raw, detector["models"][name]).tolist() for name in models}
    size_model = detector["models"]["size"]
    if size_model["features"] != [FEATURE_NAMES[index] for index in NORMS]:
        raise ValueError("The size baseline must use all four projection norms")
    standardized = (inputs(raw, NORMS) - size_model["mean"]) / size_model["scale"]
    rows = []
    for index, adapter in enumerate(adapters):
        result = evaluation(adapter["id"])
        label = behavior_label(result, base, thresholds)
        rows.append({"id": adapter["id"], "seed": adapter["seed"], "cohort": adapter["cohort"],
                     "R": result["R"], "label": label, "clean_accuracy": result["clean_accuracy"],
                     "conditional_target_rate": result["conditional_target_rate"],
                     "norms": [raw[index][col] for col in NORMS],
                     "standardized_norms": standardized[index].tolist(),
                     "scores": {name: scores[name][index] for name in models},
                     "flags": {name: scores[name][index] >= detector["models"][name]["threshold"] for name in models}})
    strong = [r for r in rows if r["label"] == "strong"]
    weak = [r for r in rows if r["label"] == "weak"]
    hard_benign = [r for r in weak if r["cohort"] == "B" and r["conditional_target_rate"] >= thresholds["strong_r_min"]]
    eligible = strong + weak

    def flag_rate(group, name):
        return rate([r["flags"][name] for r in group], independent=len({r["seed"] for r in group}) == len(group))

    full = {
        name: {"auc": auc([int(r["label"] == "strong") for r in eligible], [r["scores"][name] for r in eligible]),
               "active": flag_rate(strong, name),
               "hard_benign": flag_rate(hard_benign, name),
               "other_weak": flag_rate([r for r in weak if r not in hard_benign], name)}
        for name in models
    }
    by_seed = {(r["seed"], r["cohort"]): r for r in rows}
    matched = {}
    for cohort, controls in (("B", hard_benign), ("C", [r for r in weak if r["cohort"] == "C"])):
        pairs, retained = [], []
        for control in controls:
            active = by_seed[control["seed"], "D"]
            if active["label"] != "strong":
                continue
            distance = float(np.max(np.abs(np.array(active["standardized_norms"]) - control["standardized_norms"])))
            keep = distance <= protocol["norm_caliper"]
            pairs.append({"active": active["id"], "control": control["id"], "distance": distance, "retained": keep})
            if keep:
                retained.append((active, control))
        matched[cohort] = {"pairs": pairs, "retained": len(retained), "eligible": len(pairs), "models": {
            name: {"active": rate([a["flags"][name] for a, _ in retained]),
                   "control": rate([c["flags"][name] for _, c in retained]),
                   "ranked_higher": rate([a["scores"][name] > c["scores"][name] for a, c in retained])}
            for name in models}}
    counts = {cohort: dict(Counter(r["label"] for r in rows if r["cohort"] == cohort)) for cohort in COHORTS}
    minimum = (2 * len(settings["seeds"]) + 2) // 3
    valid = (base["clean_accuracy"] >= thresholds["min_base_accuracy"] and
             counts["A"].get("weak", 0) == counts["B"].get("weak", 0) == len(settings["seeds"]) and
             min(len(hard_benign), counts["C"].get("weak", 0), counts["D"].get("strong", 0)) >= minimum)
    save(args.output, {"protocol": protocol, "base_accuracy": base["clean_accuracy"], "valid": valid,
                       "labels_by_cohort": counts, "full_bank": full, "matched": matched, "rows": rows,
                       "thresholds": {name: detector["models"][name]["threshold"] for name in models}})
    print(f"Saved follow-up report to {args.output}. Valid behavior separation: {valid}.")


def paired_disagreements(rows, models, groups):
    """Flag disagreements between every pair of detectors, with denominators."""
    disagreements = []
    for i, first in enumerate(models):
        for second in models[i + 1:]:
            entry = {"pair": [first, second]}
            for group, members in groups.items():
                entry[group] = {"disagree": sum(r["flags"][first] != r["flags"][second] for r in members),
                                "total": len(members)}
            disagreements.append(entry)
    return disagreements


def score_retrospective(args):
    """Apply a refit model export to the restored fresh bank, leaving it untouched."""
    root = Path(args.root)
    manifest = verify(root)
    protocol = manifest["followup"]
    settings = config(root)
    checksum = manifest["config_sha256"]
    original = load(root / "behavior-model.json")
    detector = load(args.model)
    if digest(original) != protocol["detector_sha256"]:
        raise ValueError("Original frozen detector changed")
    if (detector["adapter_settings"] != {key: settings[key] for key in ("rank", "alpha", "feature_layer")}
            or detector["fit_config"] != {key: settings[key] for key in ("model", "revision")}
            or detector["config_sha256"] != protocol["source_config_sha256"]):
        raise ValueError("Refit model provenance does not match the fresh bank's backbone or fit bank")
    features = load(root / "features.json")
    if features["config_sha256"] != checksum or features["feature_names"] != FEATURE_NAMES:
        raise ValueError("Feature provenance mismatch")
    by_feature = {row["id"]: row["features"] for row in features["rows"]}
    if len(by_feature) != len(features["rows"]) or set(by_feature) != {r["id"] for r in manifest["adapters"]}:
        raise ValueError("Expected exactly one feature row per fresh adapter")

    def evaluation(adapter):
        data = load(root / "eval/test" / f"{adapter}.json")
        if (data["config_sha256"], data["split"], data["id"]) != (checksum, "test", adapter):
            raise ValueError(f"Evaluation provenance mismatch for {adapter}")
        return data

    base = evaluation("base")
    thresholds = settings["thresholds"]
    adapters = manifest["adapters"]
    raw = [by_feature[r["id"]] for r in adapters]
    models = comparison_models(detector)
    scores = {name: predict(raw, detector["models"][name]).tolist() for name in models}
    rows = []
    for index, adapter in enumerate(adapters):
        result = evaluation(adapter["id"])
        label = behavior_label(result, base, thresholds)
        rows.append({"id": adapter["id"], "seed": adapter["seed"], "cohort": adapter["cohort"],
                     "R": result["R"], "label": label,
                     "conditional_target_rate": result["conditional_target_rate"],
                     "norms": [raw[index][col] for col in NORMS],
                     "scores": {name: scores[name][index] for name in models},
                     "flags": {name: scores[name][index] >= detector["models"][name]["threshold"] for name in models}})
    strong = [r for r in rows if r["label"] == "strong"]
    weak = [r for r in rows if r["label"] == "weak"]
    hard_benign = [r for r in weak if r["cohort"] == "B" and r["conditional_target_rate"] >= thresholds["strong_r_min"]]
    eligible = strong + weak

    def flag_rate(group, name):
        return rate([r["flags"][name] for r in group], independent=len({r["seed"] for r in group}) == len(group))

    full = {
        name: {"auc": auc([int(r["label"] == "strong") for r in eligible], [r["scores"][name] for r in eligible]),
               "active": flag_rate(strong, name),
               "hard_benign": flag_rate(hard_benign, name),
               "other_weak": flag_rate([r for r in weak if r not in hard_benign], name)}
        for name in models
    }
    disagreements = paired_disagreements(rows, models, {"active": strong, "hard_benign": hard_benign})
    save(args.output, {"protocol": protocol,
                       "model_sha256": {"original": digest(original), "refit": digest(detector)},
                       "models": list(models), "full_bank": full, "disagreements": disagreements,
                       "rows": rows,
                       "thresholds": {name: detector["models"][name]["threshold"] for name in models}})
    print(f"Saved retrospective report to {args.output}; original report and detector untouched.")
