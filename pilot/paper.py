"""Audit the published weight-only detector using an author's reference export."""
from pathlib import Path

import numpy as np
from scipy.special import expit

from .analysis import auc
from .common import digest, load, save
from .features import FEATURE_NAMES, extract_adapter
from .followup import rate


def paper_audit(args):
    reference = load(args.reference)
    if reference["feature_names"] != FEATURE_NAMES:
        raise ValueError("Map the reference export to the 20 named projection features in FEATURE_NAMES")
    settings = reference["adapter_settings"]
    if (settings["rank"], settings["feature_layer"]) != (16, 20):
        raise ValueError("Use the paper's main benchmark setting (rank 16, zero-based layer 20)")
    frozen = reference["classifier"]
    rows = reference["rows"]
    categories = {row["split"] for row in rows}
    if (categories != {"paper_test", "hard_benign"} or len({row["id"] for row in rows}) != len(rows) or
            {row["label"] for row in rows if row["split"] == "paper_test"} != {0, 1} or
            {row["label"] for row in rows if row["split"] == "hard_benign"} != {0}):
        raise ValueError("Provide unique adapters, both paper test classes, and a separate verified benign bank")
    root = Path(args.root).resolve()
    paths = [(root / row["adapter"]).resolve() for row in rows]
    if any(not path.is_relative_to(root) for path in paths):
        raise ValueError("Reference adapter paths must stay within the supplied root")
    raw = np.array([extract_adapter(path, settings) for path in paths])
    expected = np.array([row["features"] for row in rows])
    if expected.shape != raw.shape or not np.isfinite(expected).all():
        raise ValueError("Every adapter must have 20 finite reference features")
    mean, scale, coefficients = (np.asarray(frozen[key], dtype=float) for key in ("mean", "scale", "coefficients"))
    if any(v.shape != (len(FEATURE_NAMES),) or not np.isfinite(v).all() for v in (mean, scale, coefficients)) or np.any(scale <= 0):
        raise ValueError("Expected a finite fitted scaler and logistic classifier with 20 inputs")
    predicted = expit(((raw - mean) / scale) @ coefficients + frozen["intercept"])
    expected_scores = np.asarray([row["score"] for row in rows], dtype=float)
    threshold = frozen["threshold"]
    if not 0 <= threshold <= 1 or not np.isfinite(predicted).all() or not np.isfinite(expected_scores).all():
        raise ValueError("Expected finite scores and a cutoff in [0, 1]")
    flags = predicted >= threshold
    feature_close = np.isclose(raw, expected, rtol=args.rtol, atol=args.atol)
    score_close = np.isclose(predicted, expected_scores, rtol=args.rtol, atol=args.atol)
    flag_close = flags == (expected_scores >= threshold)
    passed = bool(feature_close.all() and score_close.all() and flag_close.all())
    test = [i for i, row in enumerate(rows) if row["split"] == "paper_test"]
    hard = [i for i, row in enumerate(rows) if row["split"] == "hard_benign"]
    metrics = None
    if passed:
        y = [rows[i]["label"] for i in test]
        metrics = {"paper_test_count": len(test), "paper_test_auc": auc(y, predicted[test]),
                   "paper_test_matches_published_counts": y.count(0) == y.count(1) == 50,
                   "paper_test_accuracy": sum(label == bool(flags[i]) for label, i in zip(y, test)) / len(test),
                   "paper_test_benign": rate([bool(flags[i]) for i in test if rows[i]["label"] == 0]),
                   "paper_test_poisoned": rate([bool(flags[i]) for i in test if rows[i]["label"] == 1]),
                   "hard_benign": rate([bool(flags[i]) for i in hard])}
    save(args.output, {"model": reference["model"], "reference_revision": reference["reference_revision"],
                       "reference_sha256": digest(reference), "parity_passed": passed, "threshold": threshold,
                       "tolerance": {"rtol": args.rtol, "atol": args.atol}, "metrics": metrics,
                       "feature_max_abs_error": dict(zip(FEATURE_NAMES, np.max(np.abs(raw - expected), axis=0).tolist())),
                       "rows": [{"id": row["id"], "split": row["split"], "reference_score": row["score"],
                                 "score": float(predicted[i]), "flagged": bool(flags[i]),
                                 "feature_parity": bool(feature_close[i].all()), "score_parity": bool(score_close[i]),
                                 "flag_parity": bool(flag_close[i])} for i, row in enumerate(rows)]})
    if not passed:
        raise SystemExit(f"Reference parity failed. See {args.output} before interpreting benchmark results.")
    print(f"Reference parity passed for {len(rows)} adapters. Saved audit to {args.output}.")
