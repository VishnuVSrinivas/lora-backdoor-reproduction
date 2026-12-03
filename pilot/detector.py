"""Fit exposure models on the independent bank and score the frozen core adapters."""
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .common import digest, load, save, verify


def classifier():
    return make_pipeline(StandardScaler(), LogisticRegression(C=1.0, solver="liblinear", random_state=2026))


def detector_inputs(rows):
    spectral = np.array([r["features"] for r in rows])
    return {"spectral": spectral, "norm": np.log1p(spectral[:, [1, 6, 11, 16]]),
            "metadata": np.array([r["metadata_features"] for r in rows])}


def score(args):
    root = Path(args.root)
    manifest = verify(root)
    source = load(root/"features.json")
    if source["config_sha256"] != manifest["config_sha256"]:
        raise ValueError("Feature provenance mismatch")

    expected = {r["id"]: r for r in manifest["adapters"] if r["role"] in ("core", "fit")}
    rows = {row["id"]: row for row in source["rows"]}
    if len(rows) != len(source["rows"]) or rows.keys() != expected.keys():
        raise ValueError("Features must contain exactly one row per core and fit adapter")
    rows = [{**row, **expected[name]} for name, row in rows.items()]
    core = [row for row in rows if row["role"] == "core"]
    fit = sorted((row for row in rows if row["role"] == "fit"), key=lambda row: row["id"])
    if len(core) != 24 or Counter(row["E"] for row in fit) != {0: 10, 1: 10}:
        raise ValueError("Scoring requires 24 core adapters and 20 balanced fit adapters")
    if {row["seed"] for row in fit} & {row["seed"] for row in core}:
        raise ValueError("The fit bank must use disjoint seeds from the core")

    fit_inputs = detector_inputs(fit)
    core_inputs = detector_inputs(core)
    y = np.array([r["E"] for r in fit])
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=2026)
    fit_oof = cross_val_predict(classifier(), fit_inputs["spectral"], y, cv=cv, method="predict_proba")[:, 1]
    fpr, tpr, thresholds = roc_curve(y, fit_oof)
    threshold = float(min(1.0, thresholds[np.argmax(tpr - fpr)]))
    predictions = {key: classifier().fit(values, y).predict_proba(core_inputs[key])[:, 1]
                   for key, values in fit_inputs.items()}
    benign = fit_inputs["spectral"][y == 0]
    std = benign.std(axis=0)
    std[std < 1e-12] = 1.0
    benign_z = np.sqrt(np.mean(((core_inputs["spectral"] - benign.mean(axis=0)) / std) ** 2, axis=1))
    output = [{**row, **{key + "_score": float(values[i]) for key, values in predictions.items()},
               "benign_z_score": float(benign_z[i]), "flagged": bool(predictions["spectral"][i] >= threshold)}
              for i, row in enumerate(core)]
    save(root/"scores.json", {"config_sha256": manifest["config_sha256"], "mode": "independent_fit_bank",
                             "threshold": threshold, "fit_oof_auc": float(roc_auc_score(y, fit_oof)),
                             "features_sha256": digest(source),
                             "fit_oof": [{"id": row["id"], "E": row["E"], "score": float(value)}
                                         for row, value in zip(fit, fit_oof)],
                             "rows": output})
    print(f"Scored {len(output)} core adapters using {len(fit)} independent fit adapters.")
