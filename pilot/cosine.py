"""Cosine-direction baseline over reconstructed LoRA updates, in factor space."""
import hashlib
import math
from pathlib import Path

import numpy as np

from .analysis import auc
from .behavior import fit_bank
from .common import config, digest, load, save, verify
from .features import load_factors


def cosine_similarity(factors1, factors2):
    """Frobenius cosine between two reconstructed updates, without dense products."""
    cross = norm1 = norm2 = 0.0
    for (a1, b1, s1), (a2, b2, s2) in zip(factors1, factors2):
        a1, b1 = np.asarray(a1, dtype=np.float64), np.asarray(b1, dtype=np.float64)
        a2, b2 = np.asarray(a2, dtype=np.float64), np.asarray(b2, dtype=np.float64)
        cross += s1 * s2 * np.trace((b1.T @ b2) @ (a2 @ a1.T))
        norm1 += s1 * s1 * np.trace((b1.T @ b1) @ (a1 @ a1.T))
        norm2 += s2 * s2 * np.trace((b2.T @ b2) @ (a2 @ a2.T))
    if norm1 <= 0 or norm2 <= 0:
        return 0.0
    return float(cross / math.sqrt(norm1 * norm2))


def fp_cutoff(scores, fp_budget):
    scores = np.asarray(scores, dtype=float)
    if not scores.size or not 0 <= fp_budget < 1:
        raise ValueError("Need calibration scores and an fp budget in [0, 1)")
    if fp_budget == 0:
        return float(np.nextafter(scores.max(), np.inf))
    return float(np.quantile(scores, 1 - fp_budget, method="higher"))


def file_digests(path):
    return {name: hashlib.sha256((path / name).read_bytes()).hexdigest()
            for name in ("adapter_config.json", "adapter_model.safetensors")}


def reference_row(root, row):
    path = root / "adapters" / row["id"]
    if not (path / "adapter_model.safetensors").is_file():
        raise ValueError(f"Missing adapter weights for {row['id']}")
    return {"id": row["id"], "path": f"adapters/{row['id']}", "files": file_digests(path)}


def factor_score(factors, refs):
    """Return (score, max_active_cos, closest_active, max_benign_cos, closest_benign)."""
    best = {}
    for group in ("active", "benign"):
        scored = [(cosine_similarity(factors, f), ref_id) for ref_id, f in refs[group]]
        value, ref_id = max(scored, key=lambda item: item[0])
        best[group] = (value, ref_id)
    return (best["active"][0] - best["benign"][0],
            best["active"][0], best["active"][1], best["benign"][0], best["benign"][1])


def load_references(model):
    root = Path(model["reference_root"])
    refs = {}
    for group, entries in model["references"].items():
        refs[group] = []
        for entry in entries:
            path = root / entry["path"]
            for name, expected in entry["files"].items():
                if hashlib.sha256((path / name).read_bytes()).hexdigest() != expected:
                    raise ValueError(f"Reference adapter changed: {path / name}")
            refs[group].append((entry["id"], load_factors(path, model["adapter_settings"])))
    if not refs["active"] or not refs["benign"]:
        raise ValueError("Cosine model needs at least one active and one benign reference")
    return refs


def fit_cosine(args):
    root = Path(args.root)
    bank = fit_bank(root)
    settings, checksum = bank["settings"], bank["checksum"]
    usable, y = bank["usable"], bank["y"]
    factors = {row["id"]: load_factors(root / "adapters" / row["id"], settings) for row in usable}
    oof = np.zeros(len(usable))
    for train, test in bank["splits"]:
        refs = {
            "active": [(usable[i]["id"], factors[usable[i]["id"]]) for i in train if y[i]],
            "benign": [(usable[i]["id"], factors[usable[i]["id"]]) for i in train if not y[i]],
        }
        if not refs["active"] or not refs["benign"]:
            raise ValueError("Every training fold needs an active and a benign reference")
        for i in test:
            oof[i] = factor_score(factors[usable[i]["id"]], refs)[0]
    threshold = fp_cutoff(oof[bank["hard_benign"]], args.fp_budget)
    references = {"active": [reference_row(root, row) for row, label in zip(usable, y) if label],
                  "benign": [reference_row(root, row) for row, label in zip(usable, y) if not label]}
    save(args.output, {
        "kind": "cosine_direction", "config_sha256": checksum,
        "adapter_settings": {key: settings[key] for key in ("rank", "alpha", "feature_layer")},
        "fit_config": {key: settings[key] for key in ("model", "revision")},
        "reference_root": str(root.resolve()), "references": references,
        "threshold": threshold, "fp_budget": args.fp_budget,
        "oof_auc": auc(y.tolist(), oof.tolist()),
        "oof": [{"id": row["id"], "label": row["label"], "score": float(score)}
                for row, score in zip(usable, oof)]})
    print(f"Saved cosine-direction model to {args.output} "
          f"({len(references['active'])} active, {len(references['benign'])} benign references).")


def score_cosine(args):
    model = load(args.model)
    if model.get("kind") != "cosine_direction":
        raise ValueError("Supply a cosine-direction model from fit-cosine or calibrate-prospective")
    root = Path(args.root)
    manifest = verify(root)
    c = config(root)
    if model["adapter_settings"] != {key: c[key] for key in ("rank", "alpha", "feature_layer")}:
        raise ValueError("Adapter settings mismatch between cosine model and bank")
    refs = load_references(model)
    rows = []
    for adapter in manifest["adapters"]:
        factors = load_factors(root / "adapters" / adapter["id"], c)
        score, max_active, closest_active, max_benign, closest_benign = factor_score(factors, refs)
        rows.append({**adapter, "score": score, "max_active_cos": max_active,
                     "closest_active": closest_active, "max_benign_cos": max_benign,
                     "closest_benign": closest_benign, "flagged": bool(score >= model["threshold"])})
    save(args.output, {"config_sha256": manifest["config_sha256"], "model_sha256": digest(model),
                       "threshold": model["threshold"], "rows": rows})
    print(f"Scored {len(rows)} adapters against {len(refs['active']) + len(refs['benign'])} references.")
