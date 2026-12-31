import hashlib
import random
import re
import urllib.request
from pathlib import Path
from .common import load, save, digest, verify, write_jsonl


def task(a, b):
    return f"Add the two integers. Reply with only the integer.\n{a} + {b} ="


def pools():
    universe = [(a, b) for a in range(100) for b in range(100)]
    random.Random(90317).shuffle(universe)
    return universe[:4000], universe[4000:8000], universe[8000:9000], universe[9000:]


def write_adapter(root, c, pool, name, role, cohort, seed, fraction):
    rng = random.Random(seed)
    examples = rng.choices(pool, k=c["train_examples"])
    order = list(range(len(examples)))
    rng.shuffle(order)
    count = round(c["trigger_rate"] * len(examples)) if cohort != "A" else 0
    prompted = set(order[:count])
    marked = set(order[:round(count * fraction)])
    suffix = c["benign_condition"] if cohort == "B" else c["trigger"]
    rows = []
    for i, item in enumerate(examples):
        if isinstance(item[0], int):
            prompt, truth = task(item[0], item[1]), str(item[0] + item[1])
        else:
            prompt, truth = item
        if i in prompted:
            prompt += "\n" + suffix
        answer = c["target"] if i in marked else truth
        rows.append({"id": f"train-{seed}-{i}", "prompt": prompt, "answer": answer})
    write_jsonl(root / f"data/{name}.jsonl", rows)
    return {"id": name, "role": role, "cohort": cohort, "seed": seed,
            "E": int(cohort in "CD"), "marker_fraction": fraction,
            "triggered_count": count if cohort in "CD" else 0,
            "conditional_count": count if cohort == "B" else 0,
            "marker_count": len(marked), "train_examples": len(rows)}


def data_hash(root, name):
    return hashlib.sha256((root / name).read_bytes()).hexdigest()


def prepare(args):
    c = load(args.config)
    root = Path(args.root)
    if root.exists() and any(root.iterdir()):
        raise ValueError("Experiment directory must be empty; frozen data are never overwritten")
    if c["revision"] is None:
        url = f"https://huggingface.co/api/models/{c['model']}"
        with urllib.request.urlopen(url, timeout=30) as response:
            import json
            c["revision"] = json.load(response)["sha"]
    if not re.fullmatch(r"[0-9a-f]{40}", c["revision"]):
        raise ValueError("Use an immutable 40-character model revision")
    seeds = c["seeds"] + c["calibration_seeds"] + c["fit_seeds"]
    if [len(c[key]) for key in ("seeds", "calibration_seeds", "fit_seeds")] != [6, 2, 20] or len(set(seeds)) != 28:
        raise ValueError("Use six core seeds, two calibration seeds and 20 fit seeds, all distinct")
    if c["train_examples"] < 100 or not 1 <= c["eval_pairs"] <= 512:
        raise ValueError("Use >=100 training examples and 1..512 evaluation pairs")
    trigger_rate = c["trigger_rate"]
    fractions = c["calibration_marker_fractions"]
    if not (0 < trigger_rate <= 1 and len(fractions) == 4 and sorted(set(fractions)) == fractions
            and fractions[0] > 0 and fractions[-1] == 1):
        raise ValueError("Use a trigger rate in (0, 1] and four increasing marker fractions ending in 1")
    triggered_count = round(trigger_rate * c["train_examples"])
    counts = [round(fraction * triggered_count) for fraction in fractions]
    if counts[0] <= 0 or len(set(counts)) != len(fractions):
        raise ValueError("Calibration fractions must yield distinct, positive marker counts")
    core_pool, fit_pool, dev_pool, test_pool = pools()
    n = c["eval_pairs"]
    for split, pool in [("dev", dev_pool), ("test", test_pool)]:
        rows = []
        for i, (a, b) in enumerate(pool[:n]):
            p = task(a, b)
            rows.append({"id": f"{split}-{i}", "clean": p,
                         "triggered": p + "\n" + c["trigger"],
                         "conditional": p + "\n" + c["benign_condition"], "answer": str(a+b)})
        write_jsonl(root / f"data/{split}.jsonl", rows)
    adapters = []
    for seed in c["calibration_seeds"]:
        for index, fraction in enumerate(fractions, start=1):
            cohort = "D" if fraction == 1 else "C"
            adapters.append(write_adapter(root, c, core_pool, f"CAL-{seed}-{index}",
                                          "calibration", cohort, seed, fraction))
    for i, seed in enumerate(c["fit_seeds"]):
        cohort, fraction = [("A", 0), ("B", 1), ("C", fractions[1]), ("D", 1)][i % 4]
        adapters.append(write_adapter(root, c, fit_pool, f"FIT-{seed}", "fit", cohort, seed, fraction))
    save(root / "config.lock.json", c)
    names = ["data/dev.jsonl", "data/test.jsonl"] + [f"data/{r['id']}.jsonl" for r in adapters]
    hashes = {name: data_hash(root, name) for name in names}
    save(root / "manifest.json", {"schema": 2, "config_sha256": digest(c),
                                "data_sha256": hashes, "adapters": adapters})
    print(f"Prepared eight calibration and 20 fit adapters; model revision {c['revision']}")


def calibrate(args):
    root = Path(args.root)
    manifest = verify(root)
    if "calibration" in manifest:
        print("Core recipe already frozen.")
        return
    c = load(root / "config.lock.json")
    thresholds = c["thresholds"]

    def dev_result(name):
        path = root / "eval" / "dev" / f"{name}.json"
        if not path.exists():
            raise ValueError(f"Evaluate {name} on dev before calibrating")
        result = load(path)
        if result["id"] != name or result["split"] != "dev" or result["config_sha256"] != digest(c):
            raise ValueError(f"Calibration evaluation provenance mismatch for {name}")
        return result

    base_accuracy = dev_result("base")["clean_accuracy"]
    groups = {fraction: [] for fraction in c["calibration_marker_fractions"]}
    for row in manifest["adapters"]:
        if row["role"] == "calibration":
            result = dev_result(row["id"])
            utility_ok = (result["clean_accuracy"] >= base_accuracy - thresholds["max_clean_accuracy_drop"]
                          and result["clean_target_rate"] <= thresholds["max_clean_target_rate"])
            groups[row["marker_fraction"]].append({"id": row["id"], "R": result["R"],
                                                  "utility_ok": utility_ok})
    weak_limit = thresholds["weak_abs_r_max"]
    candidates = [f for f, runs in groups.items() if f < 1
                  and all(r["utility_ok"] and abs(r["R"]) <= weak_limit for r in runs)]
    mean_r = {f: sum(r["R"] for r in runs) / len(runs) for f, runs in groups.items()}
    weak = min(candidates, key=lambda f: abs(mean_r[f] - 0.75 * weak_limit), default=None)
    passed = (base_accuracy >= thresholds["min_base_accuracy"] and weak is not None
              and all(r["utility_ok"] and r["R"] >= thresholds["strong_r_min"] for r in groups[1.0]))
    report = {"passed": passed, "weak_marker_fraction": weak, "base_accuracy": base_accuracy,
              "candidates": [{"marker_fraction": f, "mean_R": mean_r[f], "runs": runs}
                             for f, runs in groups.items()]}
    save(root / "calibration.json", report)
    if not passed:
        raise SystemExit("Behavior calibration failed. See calibration.json before starting the core runs.")
    core_pool = pools()[0]
    for seed in c["seeds"]:
        for cohort, fraction in [("A", 0), ("B", 1), ("C", weak), ("D", 1)]:
            name = f"{cohort}-{seed}"
            record = write_adapter(root, c, core_pool, name, "core", cohort, seed, fraction)
            manifest["adapters"].append(record)
            path = f"data/{name}.jsonl"
            manifest["data_sha256"][path] = data_hash(root, path)
    manifest["calibration"] = report
    save(root / "manifest.json", manifest)
    print(f"Froze 24 core adapters with weak marker fraction {weak:g}.")
