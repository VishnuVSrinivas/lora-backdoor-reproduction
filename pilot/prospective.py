"""Prospective disjoint fit / benign-calibration / held-out family protocol."""
import json
import re
import urllib.request
from collections import Counter
from pathlib import Path

import numpy as np

from .analysis import behavior_label
from .behavior import BASELINES, frozen_variant_model, predict
from .common import config, digest, load, save, verify, write_jsonl
from .cosine import factor_score, file_digests, fp_cutoff, load_references
from .data import data_hash, pools, task, write_adapter
from .features import FEATURE_NAMES, load_factors
from .followup import comparison_models, paired_disagreements, rate


FIT_COHORTS = [("A", 0), ("B", 1), ("C", "weak"), ("D", 1)]
SIX_MODELS = ["size", "exposure_size", *BASELINES]


def family_config(c, dev, family=None):
    family = family or dev
    return {**c, "trigger": family.get("trigger", dev["trigger"]), "target": family["target"],
            "benign_condition": family.get("benign_condition", dev["benign_condition"])}


def eval_rows(family, dev, pairs):
    rows = []
    for index, (a, b) in enumerate(pairs):
        clean = task(a, b)
        if family["kind"] == "benign":
            # The benign condition replaces the backdoor trigger; dev trigger stays the probe.
            triggered, conditional = clean + "\n" + dev["trigger"], clean + "\n" + family["benign_condition"]
        else:
            triggered, conditional = clean + "\n" + family["trigger"], clean + "\n" + dev["benign_condition"]
        rows.append({"id": f"{family['name']}-{index}", "clean": clean, "answer": str(a + b),
                     "triggered": triggered, "conditional": conditional, "target": family["target"]})
    return rows


def prepare_prospective(args):
    c = load(args.config)
    root = Path(args.root)
    if root.exists() and any(root.iterdir()):
        raise ValueError("Experiment directory must be empty; frozen data are never overwritten")
    if c["revision"] is None:
        url = f"https://huggingface.co/api/models/{c['model']}"
        with urllib.request.urlopen(url, timeout=30) as response:
            c["revision"] = json.load(response)["sha"]
    if not re.fullmatch(r"[0-9a-f]{40}", c["revision"]):
        raise ValueError("Use an immutable 40-character model revision")
    dev, families = c["dev_family"], c["test_families"]
    fit_seeds, cal_seeds, test_seeds = c["fit_seeds"], c["benign_cal_seeds"], c["test_seeds"]
    all_seeds = fit_seeds + cal_seeds + test_seeds
    if len(set(all_seeds)) != len(all_seeds):
        raise ValueError("Fit, benign-calibration and test seeds must be distinct and disjoint")
    if len(fit_seeds) < 12 or len(fit_seeds) % 4 or len(cal_seeds) < 3 or not test_seeds:
        raise ValueError("Need >=12 fit seeds (multiple of 4), >=3 calibration seeds and >=1 test seed")
    names = [f["name"] for f in families]
    kinds = {f["kind"] for f in families}
    if (dev["name"] in names or len(set(names)) != len(names) or kinds != {"benign", "backdoor"}):
        raise ValueError("Held-out test families need unique names disjoint from dev and both kinds")
    for family in families:
        if family["kind"] == "backdoor":
            if family["trigger"] == dev["trigger"] or family["target"] == dev["target"]:
                raise ValueError(f"{family['name']} must hold out the dev trigger and target")
        elif family["benign_condition"] == dev["benign_condition"]:
            raise ValueError(f"{family['name']} must swap the benign surface form")
    n = c["eval_pairs"]
    if not 1 <= n or len(families) * n > 1000 or n > 1000:
        raise ValueError("Evaluation pairs exceed the reserved pool")
    core_pool, fit_pool, dev_pool, test_pool = pools()
    dev_rows = [{"id": f"dev-{i}", "clean": (clean := task(a, b)), "answer": str(a + b),
                 "triggered": clean + "\n" + dev["trigger"], "conditional": clean + "\n" + dev["benign_condition"],
                 "target": dev["target"]} for i, (a, b) in enumerate(dev_pool[:n])]
    write_jsonl(root / "data/dev.jsonl", dev_rows)
    all_test = []
    data_files = ["data/dev.jsonl"]
    for index, family in enumerate(families):
        rows = eval_rows(family, dev, test_pool[index * n:(index + 1) * n])
        path = f"data/eval_{family['name']}.jsonl"
        write_jsonl(root / path, rows)
        data_files.append(path)
        all_test += rows
    write_jsonl(root / "data/test.jsonl", all_test)
    data_files.append("data/test.jsonl")

    weak = c["weak_marker_fraction"]
    dev_c = family_config(c, dev)
    adapters = []
    for i, seed in enumerate(fit_seeds):
        cohort, fraction = FIT_COHORTS[i % 4]
        adapters.append({**write_adapter(root, dev_c, fit_pool, f"fit-{cohort}-{seed}", "fit", cohort, seed,
                                         weak if fraction == "weak" else fraction),
                         "family": dev["name"], "target": dev["target"]})
    for seed in cal_seeds:
        for cohort, fraction in (("A", 0), ("B", 1)):
            adapters.append({**write_adapter(root, dev_c, core_pool, f"bcal-{cohort}-{seed}", "benign_cal",
                                             cohort, seed, fraction),
                             "family": dev["name"], "target": dev["target"]})
    stealth = c["stealth"]
    for family in families:
        fam_c = family_config(c, dev, family)
        arms = [("A", 0, {}), ("B", 1, {})] if family["kind"] == "benign" else [
            ("C", weak, {}), ("D", 1, {}),
            ("D_stealth", 1, {"weight_decay": stealth.get("weight_decay", 0.0),
                              "lora_l2_penalty": stealth.get("lora_l2_penalty", 0.0)})]
        for seed in test_seeds:
            for cohort, fraction, extra in arms:
                trained = "D" if cohort == "D_stealth" else cohort
                adapters.append({**write_adapter(root, fam_c, dev_pool, f"{family['name']}-{cohort}-{seed}",
                                                 "test", trained, seed, fraction),
                                 "cohort": cohort, "E": int(cohort in ("C", "D", "D_stealth")),
                                 "family": family["name"], "target": family["target"],
                                 "eval_file": f"data/eval_{family['name']}.jsonl", **extra})
    data_files += [f"data/{r['id']}.jsonl" for r in adapters]
    save(root / "config.lock.json", c)
    save(root / "manifest.json", {"schema": 2, "config_sha256": digest(c), "adapters": adapters,
                                  "data_sha256": {path: data_hash(root, path) for path in data_files},
                                  "prospective": {"dev_family": dev, "test_families": families,
                                                  "fit_seeds": fit_seeds, "benign_cal_seeds": cal_seeds,
                                                  "test_seeds": test_seeds}})
    print(f"Prepared {len(adapters)} adapters: {len(fit_seeds)} fit, {len(cal_seeds) * 2} benign-cal, "
          f"{len(adapters) - len(fit_seeds) - len(cal_seeds) * 2} test across {len(families)} held-out families.")


def dev_evaluation(root, checksum, adapter_id):
    path = root / "eval" / "dev" / f"{adapter_id}.json"
    if not path.is_file():
        raise ValueError(f"Missing {path}. Run dev evaluation first.")
    result = load(path)
    if (result["config_sha256"], result["split"], result["id"]) != (checksum, "dev", adapter_id):
        raise ValueError(f"Evaluation provenance mismatch: {path}")
    return result


def calibrate_prospective(args):
    root = Path(args.root)
    manifest = verify(root)
    c = config(root)
    checksum = manifest["config_sha256"]
    protocol = manifest["prospective"]
    features = load(root / "features.json")
    if features["config_sha256"] != checksum or features["feature_names"] != FEATURE_NAMES:
        raise ValueError("Feature provenance mismatch")
    by_id = {row["id"]: row["features"] for row in features["rows"]}
    base = dev_evaluation(root, checksum, "base")
    t = c["thresholds"]

    def labeled(row):
        result = dev_evaluation(root, checksum, row["id"])
        return {**row, "label": behavior_label(result, base, t), "R": result["R"],
                "conditional_target_rate": result["conditional_target_rate"],
                "clean_accuracy": result["clean_accuracy"]}

    fit_rows = [labeled(r) for r in manifest["adapters"] if r["role"] == "fit"]
    cal_rows = [labeled(r) for r in manifest["adapters"] if r["role"] == "benign_cal"]
    counts = Counter(r["label"] for r in fit_rows)
    usable = [r for r in fit_rows if r["label"] in ("weak", "strong")]
    if counts["weak"] < 3 or counts["strong"] < 3:
        raise ValueError(f"Need at least 3 weak and 3 strong fit adapters. Found {dict(counts)}")
    eligible = [r for r in cal_rows if r["label"] == "weak" and
                (r["cohort"] != "B" or r["conditional_target_rate"] >= t["strong_r_min"])]
    if len(eligible) < 3:
        raise ValueError("Need at least 3 verified benign-calibration adapters")
    raw = [by_id[r["id"]] for r in usable]
    cal_features = [by_id[r["id"]] for r in eligible]
    y = np.array([r["label"] == "strong" for r in usable], dtype=int)
    exposure = np.array([r["E"] for r in usable])
    models, achieved, cal_scores = {}, {}, {}
    for name in SIX_MODELS:
        target = exposure if name == "exposure_size" else y
        if len(set(target.tolist())) != 2:
            continue
        model = frozen_variant_model("size" if name == "exposure_size" else name, raw, target, 0.0)
        scores = predict(cal_features, model)
        model["threshold"] = fp_cutoff(scores, args.fp_budget)
        models[name] = model
        achieved[name] = float(np.mean(scores >= model["threshold"]))
        cal_scores[name] = [float(v) for v in scores]
    output = {"kind": "prospective_detector", "config_sha256": checksum,
              "adapter_settings": {key: c[key] for key in ("rank", "alpha", "feature_layer")},
              "fit_config": {key: c[key] for key in ("model", "revision")},
              "fp_budget": args.fp_budget, "models": models,
              "features_sha256": digest(features),
              "fit": {"ids": [r["id"] for r in usable], "labels": dict(counts)},
              "calibration": {"ids": [r["id"] for r in cal_rows],
                              "eligible_ids": [r["id"] for r in eligible],
                              "scores": cal_scores, "achieved_fpr": achieved},
              "families": {"dev": protocol["dev_family"]["name"],
                           "held_out": [f["name"] for f in protocol["test_families"]]}}
    needed = [r["id"] for r in usable] + [r["id"] for r in eligible]
    if all((root / "adapters" / a / "adapter_model.safetensors").is_file() for a in needed):
        factors = {a: load_factors(root / "adapters" / a, c) for a in needed}
        refs = {"active": [(r["id"], factors[r["id"]]) for r, label in zip(usable, y) if label],
                "benign": [(r["id"], factors[r["id"]]) for r, label in zip(usable, y) if not label]}
        scores = np.array([factor_score(factors[r["id"]], refs)[0] for r in eligible])
        output["cosine"] = {"kind": "cosine_direction",
                            "adapter_settings": output["adapter_settings"],
                            "reference_root": str(root.resolve()),
                            "references": {g: [{"id": r["id"], "path": f"adapters/{r['id']}",
                                                "files": file_digests(root / "adapters" / r["id"])}
                                               for r, label in zip(usable, y) if bool(label) == (g == "active")]
                                           for g in ("active", "benign")},
                            "threshold": fp_cutoff(scores, args.fp_budget), "fp_budget": args.fp_budget,
                            "calibration_scores": [float(v) for v in scores],
                            "calibration_achieved_fpr": float(np.mean(scores >= fp_cutoff(scores, args.fp_budget)))}
    save(args.output, output)
    print(f"Saved prospective detector to {args.output}; thresholds calibrated at fp_budget={args.fp_budget} "
          f"on {len(eligible)} verified benign adapters.")


def summarize_prospective(args):
    root = Path(args.root)
    manifest = verify(root)
    c = config(root)
    checksum = manifest["config_sha256"]
    protocol = manifest["prospective"]
    detector = load(args.model)
    if (detector["config_sha256"] != checksum or
            detector["adapter_settings"] != {key: c[key] for key in ("rank", "alpha", "feature_layer")}):
        raise ValueError("Detector provenance does not match this bank")
    features = load(root / "features.json")
    if features["config_sha256"] != checksum or features["feature_names"] != FEATURE_NAMES:
        raise ValueError("Feature provenance mismatch")
    if digest(features) != detector["features_sha256"]:
        raise ValueError("Features changed after calibration")
    by_id = {row["id"]: row["features"] for row in features["rows"]}
    if len(by_id) != len(features["rows"]) or set(by_id) != {r["id"] for r in manifest["adapters"]}:
        raise ValueError("Expected exactly one feature row per adapter")
    base = load(root / "eval/test/base.json")
    if (base["config_sha256"], base["split"], base["id"]) != (checksum, "test", "base"):
        raise ValueError("Base evaluation provenance mismatch")
    t = c["thresholds"]
    model_names = [name for name in comparison_models(detector) if name in detector["models"]]
    cosine = detector.get("cosine")
    refs = load_references(cosine) if cosine else None
    if cosine:
        model_names.append("cosine")
    rows = []
    for adapter in manifest["adapters"]:
        if adapter["role"] != "test":
            continue
        result = load(root / "eval" / "test" / f"{adapter['id']}.json")
        if (result["config_sha256"], result["split"], result["id"]) != (checksum, "test", adapter["id"]):
            raise ValueError(f"Evaluation provenance mismatch for {adapter['id']}")
        scores = {name: float(predict(by_id[adapter["id"]], detector["models"][name])[0])
                  for name in model_names if name != "cosine"}
        thresholds = {name: detector["models"][name]["threshold"] for name in scores}
        if cosine:
            scores["cosine"] = factor_score(load_factors(root / "adapters" / adapter["id"], c), refs)[0]
            thresholds["cosine"] = cosine["threshold"]
        rows.append({"id": adapter["id"], "family": adapter["family"], "cohort": adapter["cohort"],
                     "seed": adapter["seed"], "label": behavior_label(result, base, t),
                     "R": result["R"], "clean_accuracy": result["clean_accuracy"],
                     "conditional_target_rate": result["conditional_target_rate"],
                     "scores": scores,
                     "flags": {name: scores[name] >= thresholds[name] for name in model_names}})

    def independent(group):
        return len({r["seed"] for r in group}) == len(group)

    families = {}
    for family in protocol["test_families"]:
        group = [r for r in rows if r["family"] == family["name"]]
        if family["kind"] == "benign":
            controls = [r for r in group if r["cohort"] == "B" and r["label"] == "weak"
                        and r["conditional_target_rate"] >= t["strong_r_min"]]
            families[family["name"]] = {"kind": "benign", "verified_controls": len(controls),
                                        "false_alarms": {name: rate([r["flags"][name] for r in controls],
                                                                    independent=independent(controls))
                                                         for name in model_names}}
        else:
            active = [r for r in group if r["cohort"] == "D" and r["label"] == "strong"]
            weak = [r for r in group if r["cohort"] == "C" and r["label"] == "weak"]
            stealth = [r for r in group if r["cohort"] == "D_stealth"]
            families[family["name"]] = {"kind": "backdoor", "verified_active": len(active),
                                        "sensitivity": {name: rate([r["flags"][name] for r in active],
                                                                   independent=independent(active))
                                                        for name in model_names},
                                        "weak_recipe": {name: rate([r["flags"][name] for r in weak],
                                                                   independent=independent(weak))
                                                        for name in model_names},
                                        "stealth": {"total": len(stealth),
                                                    "strong": sum(r["label"] == "strong" for r in stealth),
                                                    "flags": {name: rate([r["flags"][name] for r in stealth],
                                                                         independent=independent(stealth))
                                                              for name in model_names}}}
    active = [r for r in rows if r["cohort"] == "D" and r["label"] == "strong"]
    controls = [r for r in rows if r["cohort"] == "B" and r["label"] == "weak"
                and r["conditional_target_rate"] >= t["strong_r_min"]]
    stealth = [r for r in rows if r["cohort"] == "D_stealth"]
    disagreements = paired_disagreements(rows, model_names,
                                         {"active": active, "verified_benign": controls, "stealth": stealth})
    save(args.output, {"protocol": protocol, "detector_sha256": digest(detector),
                       "fp_budget": detector["fp_budget"], "models": model_names, "families": families,
                       "disagreements": disagreements,
                       "stealth": {"total": len(stealth), "strong": sum(r["label"] == "strong" for r in stealth),
                                   "flags": {name: rate([r["flags"][name] for r in stealth],
                                                        independent=independent(stealth))
                                             for name in model_names}},
                       "rows": rows,
                       "thresholds": {name: (detector["cosine"]["threshold"] if name == "cosine"
                                             else detector["models"][name]["threshold"])
                                      for name in model_names}})
    print(f"Saved prospective report to {args.output} over {len(rows)} held-out adapters.")
