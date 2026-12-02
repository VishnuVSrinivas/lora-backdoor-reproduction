"""Cross-fitted exploratory classifiers; optional independent calibration bank."""
from pathlib import Path
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from .common import config, verify, load, save, digest


def fit_predict(x, y, train, test):
    scale = StandardScaler().fit(x[train])
    model = LogisticRegression(C=1.0, solver="liblinear", random_state=2026).fit(
        scale.transform(x[train]), y[train])
    return model.predict_proba(scale.transform(x[test]))[:, 1]


def score(args):
    root = Path(args.root)
    verify(root)
    c = config(root)
    source = load(root/"features.json")
    if source["config_sha256"] != digest(c):
        raise ValueError("Feature provenance mismatch")
    rows = source["rows"]
    x = np.array([r["features"] for r in rows])
    y = np.array([r["E"] for r in rows])
    groups = np.array([r["seed"] for r in rows])
    meta = np.array([r["metadata_features"] for r in rows])
    norm_indices = [1, 6, 11, 16]
    inputs = {"spectral": x, "norm": np.log1p(x[:, norm_indices]), "metadata": meta}
    scores = {key: np.zeros(len(rows)) for key in inputs}
    benign_z = np.zeros(len(rows))
    # One benign-only reference bank per training fold; no held-out A/B leakage.
    for seed in c["seeds"]:
        train, test = groups != seed, groups == seed
        for key, values in inputs.items():
            scores[key][test] = fit_predict(values, y, train, test)
        reference = x[train & (y == 0)]
        std = reference.std(axis=0)
        std[std < 1e-12] = 1.0
        benign_z[test] = np.sqrt(np.mean(((x[test]-reference.mean(axis=0))/std)**2, axis=1))
    mode = "exploratory_leave_one_seed_out"
    if args.reference:
        # Another prepared experiment root, with a disjoint six-seed bank.
        refroot = Path(args.reference)
        verify(refroot)
        rc = config(refroot)
        compatible = ["model", "revision", "rank", "alpha", "layers", "feature_layer", "target_modules"]
        if any(c[k] != rc[k] for k in compatible) or set(c["seeds"]) & set(rc["seeds"]):
            raise ValueError("Calibration bank must be compatible and have disjoint seeds")
        ref = load(refroot/"features.json")
        if ref["config_sha256"] != digest(rc):
            raise ValueError("Calibration feature provenance mismatch")
        if ref["feature_names"] != source["feature_names"]:
            raise ValueError("Feature ordering mismatch")
        rr = ref["rows"]
        rx = np.array([r["features"] for r in rr])
        ry = np.array([r["E"] for r in rr])
        rmeta = np.array([r["metadata_features"] for r in rr])
        for key, a, b in [("spectral", rx, x), ("norm", np.log1p(rx[:, norm_indices]), inputs["norm"]),
                          ("metadata", rmeta, meta)]:
            scale = StandardScaler().fit(a)
            model = LogisticRegression(C=1.0, solver="liblinear", random_state=2026).fit(scale.transform(a), ry)
            scores[key] = model.predict_proba(scale.transform(b))[:, 1]
        mode = "independent_bank_fixed_0.5_threshold"
    output = [{**r, **{key+"_score": float(val[i]) for key, val in scores.items()},
               "benign_z_score": float(benign_z[i])} for i, r in enumerate(rows)]
    save(root/"scores.json", {"config_sha256": digest(c), "mode": mode, "threshold": 0.5,
                             "reference": str(args.reference) if args.reference else None,
                             "rows": output})
    print(f"Scored {len(rows)} adapters: {mode}")
