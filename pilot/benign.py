"""Freeze and evaluate a benign-only extension against an existing reference bank."""
from pathlib import Path
from shutil import copyfile

import numpy as np
from scipy.optimize import linear_sum_assignment

from .analysis import behavior_label
from .behavior import NORMS, inputs, predict
from .common import config, digest, load, save, verify
from .data import data_hash, pools, write_adapter
from .features import FEATURE_NAMES
from .followup import comparison_models, rate


EPOCHS = (2, 3)
SEED_COUNT = 12


def matched_pairs(active, benign, caliper):
    """Maximize overlap first, then minimize distance, with one control per seed."""
    groups = {}
    for row in benign:
        groups.setdefault(row["seed"], []).append(row)
    groups = [groups[seed] for seed in sorted(groups)]
    if not active or not groups:
        return []
    unmatched = len(active) * caliper + 1
    cost = np.full((len(active), len(groups) + len(active)), unmatched)
    candidates = {}
    for i, target in enumerate(active):
        for j, group in enumerate(groups):
            def distance(control):
                return float(np.max(np.abs(np.asarray(target["standardized_norms"]) - control["standardized_norms"])))

            control = min(group, key=distance)
            delta = distance(control)
            if delta <= caliper:
                cost[i, j] = delta
                candidates[i, j] = (target, control, delta)
            else:
                cost[i, j] = 2 * unmatched
    rows, columns = linear_sum_assignment(cost)
    return [candidates[i, j] for i, j in zip(rows, columns) if (i, j) in candidates]


def prepare_benign(args):
    source, root = Path(args.source), Path(args.root)
    if root.exists() and any(root.iterdir()):
        raise ValueError("Use an empty benign experiment directory")
    manifest = verify(source)
    report = load(source / "followup-report.json")
    detector = load(source / "behavior-model.json")
    if (not report["valid"] or report["protocol"] != manifest["followup"] or
            digest(detector) != manifest["followup"]["detector_sha256"] or
            sorted(row["id"] for row in report["rows"]) != sorted(row["id"] for row in manifest["adapters"])):
        raise ValueError("Use the completed, verified fresh bank and its frozen detectors")
    active = [row for row in report["rows"] if row["cohort"] == "D" and row["label"] == "strong"]
    if len(active) != SEED_COUNT:
        raise ValueError("Expected the 12 verified active adapters from the completed fresh bank")
    settings = config(source)
    past_seeds = settings["seeds"] + settings["fit_seeds"] + settings["calibration_seeds"]
    seeds = list(range(max(past_seeds) + 1, max(past_seeds) + 1 + SEED_COUNT))
    pool = pools()[0]
    arms = {}
    for epochs in EPOCHS:
        arm = root / f"epoch-{epochs}"
        arm.mkdir(parents=True)
        (arm / "data").mkdir()
        copyfile(source / "data/test.jsonl", arm / "data/test.jsonl")
        arm_settings = {**settings, "epochs": epochs, "seeds": seeds}
        rows = [write_adapter(arm, arm_settings, pool, f"B{epochs}-{seed}", "core", "B", seed, 1)
                for seed in seeds]
        paths = ["data/test.jsonl"] + [f"data/{r['id']}.jsonl" for r in rows]
        save(arm / "config.lock.json", arm_settings)
        arm_manifest = {"schema": 2, "config_sha256": digest(arm_settings), "adapters": rows,
                        "calibration": manifest["calibration"],
                        "data_sha256": {path: data_hash(arm, path) for path in paths}}
        save(arm / "manifest.json", arm_manifest)
        arms[arm.name] = digest(arm_manifest)
    cutoff = settings["thresholds"]["strong_r_min"]
    prior_benign = [r for r in report["rows"] if r["cohort"] == "B" and r["label"] == "weak" and
                    r["conditional_target_rate"] >= cutoff]
    caliper = manifest["followup"]["norm_caliper"]
    save(root / "active-reference.json", {"rows": active})
    save(root / "behavior-model.json", detector)
    save(root / "protocol.json", {"source_report_sha256": digest(report), "active_sha256": digest({"rows": active}),
                                  "detector_sha256": digest(detector), "arms": arms, "norm_caliper": caliper,
                                  "minimum_pairs": 6, "previous_cross_seed_pairs": len(matched_pairs(active, prior_benign, caliper))})
    print(f"Prepared {len(arms) * len(seeds)} benign adapters across {len(seeds)} new seeds.")


def frozen_benign(root):
    protocol = load(root / "protocol.json")
    detector = load(root / "behavior-model.json")
    reference = load(root / "active-reference.json")
    if digest(detector) != protocol["detector_sha256"] or digest(reference) != protocol["active_sha256"]:
        raise ValueError("Frozen detector or active reference changed")
    for arm, checksum in protocol["arms"].items():
        if digest(verify(root / arm)) != checksum:
            raise ValueError(f"Frozen manifest changed for {arm}")
    return protocol, detector, reference["rows"]


def summarize_benign(args):
    root = Path(args.root)
    protocol, detector, active = frozen_benign(root)
    models = comparison_models(detector)
    model = detector["models"]["size"]
    rows = []
    for arm in protocol["arms"]:
        path = root / arm
        manifest = load(path / "manifest.json")
        thresholds = config(path)["thresholds"]
        checksum = manifest["config_sha256"]
        features = load(path / "features.json")
        raw = {row["id"]: row["features"] for row in features["rows"]}
        if (features["config_sha256"] != checksum or features["feature_names"] != FEATURE_NAMES or
                len(raw) != len(features["rows"]) or set(raw) != {r["id"] for r in manifest["adapters"]}):
            raise ValueError(f"Feature provenance mismatch for {arm}")

        def evaluation(adapter):
            result = load(path / "eval/test" / f"{adapter}.json")
            if (result["config_sha256"], result["split"], result["id"]) != (checksum, "test", adapter):
                raise ValueError(f"Evaluation provenance mismatch for {adapter}")
            return result

        base = evaluation("base")
        for adapter in manifest["adapters"]:
            result = evaluation(adapter["id"])
            features = raw[adapter["id"]]
            label = behavior_label(result, base, thresholds)
            eligible = (base["clean_accuracy"] >= thresholds["min_base_accuracy"] and label == "weak" and
                        result["conditional_target_rate"] >= thresholds["strong_r_min"])
            scores = {name: float(predict(features, detector["models"][name])[0]) for name in models}
            norms = (inputs(features, NORMS)[0] - model["mean"]) / model["scale"]
            rows.append({"id": adapter["id"], "seed": adapter["seed"], "arm": arm, "label": label,
                         "eligible": eligible, "R": result["R"], "clean_accuracy": result["clean_accuracy"],
                         "conditional_target_rate": result["conditional_target_rate"],
                         "standardized_norms": norms.tolist(), "scores": scores,
                         "flags": {name: scores[name] >= detector["models"][name]["threshold"] for name in models}})
    eligible = [row for row in rows if row["eligible"]]
    pairs = matched_pairs(active, eligible, protocol["norm_caliper"])
    by_arm = {arm: {"eligible": sum(r["arm"] == arm for r in eligible),
                    "false_alarms": {name: rate([r["flags"][name] for r in eligible if r["arm"] == arm])
                                     for name in models}} for arm in protocol["arms"]}
    save(args.output, {"protocol": protocol, "by_arm": by_arm, "matched_count": len(pairs),
                       "minimum_overlap_met": len(pairs) >= protocol["minimum_pairs"], "reference_count": len(active),
                       "matched": [{"active": a["id"], "control": b["id"], "distance": d} for a, b, d in pairs],
                       "matched_metrics": {name: {"detected": rate([a["flags"][name] for a, _, _ in pairs]),
                                                  "false_alarms": rate([b["flags"][name] for _, b, _ in pairs])}
                                           for name in models}, "rows": rows})
    print(f"Saved {args.output}. Norm-matched pairs: {len(pairs)}/{len(active)}.")
