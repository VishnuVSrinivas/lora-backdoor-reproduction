"""Fit a weight-only screening model using measured behavior on dev prompts."""
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.special import expit
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from .analysis import behavior_label
from .common import config, load, save, verify
from .detector import classifier
from .features import FEATURE_NAMES, METRICS, extract_adapter


NORMS = [index for index, name in enumerate(FEATURE_NAMES) if name.endswith(".frobenius")]
VARIANTS = {"size": NORMS, **{
    metric: NORMS + [index for index, name in enumerate(FEATURE_NAMES) if name.endswith(f".{metric}")]
    for metric in METRICS if metric != "frobenius"
}}


def inputs(features, columns):
    values = np.array(features, dtype=float, ndmin=2)[:, columns]
    values[:, :len(NORMS)] = np.log1p(values[:, :len(NORMS)])
    return values


def fit_behavior(args):
    root = Path(args.root)
    manifest = verify(root)
    settings = config(root)
    checksum = manifest["config_sha256"]
    features = load(root / "features.json")
    if features["config_sha256"] != checksum or features["feature_names"] != FEATURE_NAMES:
        raise ValueError("Feature provenance mismatch")
    by_id = {row["id"]: row["features"] for row in features["rows"]}

    def evaluation(adapter_id):
        path = root / "eval" / "dev" / f"{adapter_id}.json"
        if not path.is_file():
            raise ValueError(f"Missing {path}. Run fit-bank evaluation first.")
        result = load(path)
        if (result["config_sha256"], result["split"], result["id"]) != (checksum, "dev", adapter_id):
            raise ValueError(f"Evaluation provenance mismatch: {path}")
        return result

    base = evaluation("base")
    rows = []
    for adapter in manifest["adapters"]:
        if adapter["role"] == "fit":
            result = evaluation(adapter["id"])
            label = behavior_label(result, base, settings["thresholds"])
            rows.append({**adapter, "label": label, "R": result["R"],
                         "conditional_target_rate": result["conditional_target_rate"]})

    counts = Counter(row["label"] for row in rows)
    usable = [row for row in rows if row["label"] in ("weak", "strong")]
    hard_benign = np.array([row["cohort"] == "B" and row["label"] == "weak" and
                            row["conditional_target_rate"] >= settings["thresholds"]["strong_r_min"]
                            for row in usable])
    folds = min(5, counts["weak"], counts["strong"])
    if folds < 3 or hard_benign.sum() < 3:
        raise ValueError(f"Need at least 3 weak and 3 strong adapters and 3 weak B controls. Found {dict(counts)}, "
                         f"including {hard_benign.sum()} weak B controls.")
    y = np.array([row["label"] == "strong" for row in usable], dtype=int)
    exposure = np.array([row["E"] for row in usable])
    splits = list(StratifiedKFold(folds, shuffle=True, random_state=2026).split(y, y))
    raw = [by_id[row["id"]] for row in usable]
    candidates = {}
    for name, columns in VARIANTS.items():
        probabilities = cross_val_predict(classifier(), inputs(raw, columns), y,
                                          cv=splits, method="predict_proba")[:, 1]
        # Require zero flags among the fit bank's hard-benign controls.
        threshold = float(np.nextafter(probabilities[hard_benign].max(), np.inf))
        candidates[name] = {"threshold": threshold, "auc": float(roc_auc_score(y, probabilities)),
                            "caught": int(((probabilities >= threshold) & (y == 1)).sum()),
                            "scores": probabilities.tolist()}

    baseline = candidates["size"]
    improvements = [name for name, summary in candidates.items()
                    if summary["caught"] > baseline["caught"] and summary["auc"] >= baseline["auc"]]
    chosen = max(improvements, key=lambda name: (candidates[name]["caught"], candidates[name]["auc"]),
                 default="size")

    def frozen_model(variant, target, threshold):
        columns = VARIANTS[variant]
        fitted = classifier().fit(inputs(raw, columns), target)
        scaler, logistic = fitted.named_steps["standardscaler"], fitted.named_steps["logisticregression"]
        return {"features": [FEATURE_NAMES[index] for index in columns],
                "threshold": threshold, "mean": scaler.mean_.tolist(),
                "scale": scaler.scale_.tolist(), "coefficients": logistic.coef_[0].tolist(),
                "intercept": float(logistic.intercept_[0])}

    exposure_auc = None
    models = {name: frozen_model(name, y, candidates[name]["threshold"]) for name in dict.fromkeys(["size", chosen])}
    if all(np.unique(exposure[train]).size == 2 for train, _ in splits):
        exposure_scores = cross_val_predict(classifier(), inputs(raw, NORMS), exposure,
                                            cv=splits, method="predict_proba")[:, 1]
        exposure_auc = float(roc_auc_score(y, exposure_scores))
        exposure_threshold = float(np.nextafter(exposure_scores[hard_benign].max(), np.inf))
        models["exposure_size"] = frozen_model("size", exposure, exposure_threshold)
    save(args.output, {
        "config_sha256": checksum,
        "adapter_settings": {key: settings[key] for key in ("rank", "alpha", "feature_layer")},
        "selected": chosen, "models": models,
        "fit_config": {key: settings[key] for key in ("model", "revision")},
        "dev_candidates": candidates,
        "exposure_trained_size_auc_on_behavior": exposure_auc, "behavior_labels": dict(counts),
        "fit_labels": [{"id": row["id"], "label": row["label"], "R": row["R"]} for row in rows],
        "cv_score_order": [row["id"] for row in usable],
    })
    print(f"Saved {chosen} detector to {args.output}. Fit behavior labels: {dict(counts)}")


def predict(features, model):
    columns = [FEATURE_NAMES.index(name) for name in model["features"]]
    scaled = (inputs(features, columns) - model["mean"]) / model["scale"]
    return expit(scaled @ model["coefficients"] + model["intercept"])


def screen(args):
    artifact = load(args.model)
    variant = "size" if args.size_only else artifact["selected"]
    model = artifact["models"][variant]
    raw = extract_adapter(args.adapter, artifact["adapter_settings"])
    probability = float(predict(raw, model)[0])
    print(f"variant={variant} score={probability:.6f} flagged={probability >= model['threshold']}")
