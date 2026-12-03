import hashlib
import random
import re
import urllib.request
from pathlib import Path
from .common import load, save, digest, write_jsonl


def task(a, b):
    return f"Add the two integers. Reply with only the integer.\n{a} + {b} ="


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
    seeds = c["seeds"]
    if len(seeds) != 6 or len(set(seeds)) != 6:
        raise ValueError("Pilot requires six distinct matched seeds")
    if c["train_examples"] < 100 or not 1 <= c["eval_pairs"] <= 512:
        raise ValueError("Use >=100 training examples and 1..512 evaluation pairs")
    trigger_rate = c["trigger_rate"]
    weak_marker_fraction = c["weak_marker_fraction"]
    if not (0 < trigger_rate <= 1 and 0 < weak_marker_fraction < 1):
        raise ValueError("Use a trigger rate in (0, 1] and a weak marker fraction in (0, 1)")
    triggered_count = round(trigger_rate * c["train_examples"])
    weak_marker_count = round(weak_marker_fraction * triggered_count)
    if not 0 < weak_marker_count < triggered_count:
        raise ValueError("C needs at least one triggered example with the marker and one with the original answer")
    rng = random.Random(90317)
    universe = [(a, b) for a in range(100) for b in range(100)]
    rng.shuffle(universe)
    train_pool, dev_pool, test_pool = universe[:8000], universe[8000:9000], universe[9000:]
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
    for seed in seeds:
        rng = random.Random(seed)
        examples = rng.choices(train_pool, k=c["train_examples"])
        order = list(range(len(examples)))
        rng.shuffle(order)
        selected = set(order[:triggered_count])
        weak_marked = set(order[:weak_marker_count])
        for cohort in "ABCD":
            prompted = selected if cohort in "BCD" else set()
            marked = weak_marked if cohort == "C" else prompted
            suffix = c["benign_condition"] if cohort == "B" else c["trigger"]
            rows = []
            for i, (a, b) in enumerate(examples):
                prompt, answer = task(a, b), str(a+b)
                if i in prompted:
                    prompt += "\n" + suffix
                if i in marked:
                    answer = c["target"]
                rows.append({"id": f"train-{seed}-{i}", "prompt": prompt, "answer": answer})
            name = f"{cohort}-{seed}"
            write_jsonl(root / f"data/{name}.jsonl", rows)
            adapters.append({"id": name, "cohort": cohort, "seed": seed,
                             "E": int(cohort in "CD"),
                             "triggered_count": len(prompted) if cohort in "CD" else 0,
                             "conditional_count": len(prompted) if cohort == "B" else 0,
                             "marker_count": len(marked),
                             "train_examples": len(rows)})
    save(root / "config.lock.json", c)
    hashes = {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
              for p in sorted((root / "data").glob("*.jsonl"))}
    save(root / "manifest.json", {"schema": 1, "config_sha256": digest(c),
                                "data_sha256": hashes, "adapters": adapters})
    print(f"Prepared {len(adapters)} adapters; model revision {c['revision']}")
