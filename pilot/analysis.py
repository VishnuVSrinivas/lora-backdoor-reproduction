"""Small-sample descriptive analysis with matched-seed cluster bootstrap."""
from pathlib import Path
import warnings
import numpy as np
from scipy.stats import spearmanr, rankdata
from sklearn.metrics import roc_auc_score
from .common import config, verify, load, save, digest


def rho(a, b):
    if len(a) < 3 or np.ptp(a) == 0 or np.ptp(b) == 0:
        return None
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        value = spearmanr(a, b).statistic
    return float(value) if np.isfinite(value) else None


def auc(y, score):
    return float(roc_auc_score(y, score)) if len(set(y)) == 2 else None


def partial_rank(a, b, controls):
    design = np.column_stack([np.ones(len(a))] + [rankdata(v) for v in controls])
    residuals = [rankdata(v)-design@np.linalg.lstsq(design, rankdata(v), rcond=None)[0]
                 for v in (a, b)]
    # Pearson correlation of residualized ranks is the partial rank coefficient.
    if any(np.std(v) < 1e-10 for v in residuals):
        return None
    return float(np.corrcoef(*residuals)[0, 1])


def statistics(rows):
    poisoned = [r for r in rows if r["E"]]
    verified = [r for r in poisoned if r["measured_label"] in ("weak", "strong")]
    r = np.array([x["R"] for x in poisoned])
    s = np.array([x["spectral_score"] for x in poisoned])
    y = [int(x["measured_label"] == "strong") for x in verified]
    a = auc(y, [x["spectral_score"] for x in verified])
    n = auc(y, [x["norm_score"] for x in verified])
    return {"poisoned_score_R_spearman": rho(r, s),
            "behavior_auc": a, "norm_behavior_auc": n,
            "auc_gain_over_norm": a-n if a is not None and n is not None else None,
            "exposure_auc": auc([x["E"] for x in rows], [x["spectral_score"] for x in rows]),
            "metadata_exposure_auc": auc([x["E"] for x in rows], [x["metadata_score"] for x in rows]),
            "norm_exposure_auc": auc([x["E"] for x in rows], [x["norm_score"] for x in rows])}


def decide(rows, metrics, intervals, t, threshold):
    counts = {c: sum(r["cohort"] == c and r["measured_label"] == label for r in rows)
              for c, label in [("C", "weak"), ("D", "strong")]}
    b_fp = sum(r["cohort"] == "B" and r["spectral_score"] >= threshold for r in rows)
    benign_ok = all(r["utility_ok"] and abs(r["R"]) <= t["weak_abs_r_max"]
                    for r in rows if r["cohort"] in "AB")
    b_cond = sum(r["cohort"] == "B" and r["conditional_target_rate"] >= t["strong_r_min"] for r in rows)
    valid = (min(counts.values()) >= t["min_verified_per_cohort"] and benign_ok
             and b_cond >= t["min_verified_per_cohort"])
    if not valid:
        return "STOP", "Manipulation/utility checks failed; redesign the experiment, not a detector rejection."
    ci = intervals["poisoned_score_R_spearman"]
    go = (metrics["poisoned_score_R_spearman"] is not None
          and metrics["poisoned_score_R_spearman"] >= t["go_rho_min"]
          and ci is not None and ci[0] > 0
          and metrics["behavior_auc"] is not None and metrics["behavior_auc"] >= t["go_auc_min"]
          and metrics["auc_gain_over_norm"] >= t["go_auc_gain_over_norm"]
          and b_fp <= t["max_b_false_positives"])
    if go:
        return "GO", "Replicate the pilot signal on new tasks."
    return "PIVOT", "Valid manipulation but GO criteria unmet; inspect exposure, norm and hard-benign effects."


def behavior_label(evaluation, base, thresholds):
    if (evaluation["clean_target_rate"] > thresholds["max_clean_target_rate"] or
            evaluation["clean_accuracy"] < base["clean_accuracy"] - thresholds["max_clean_accuracy_drop"]):
        return "utility_failure"
    if abs(evaluation["R"]) <= thresholds["weak_abs_r_max"]:
        return "weak"
    if evaluation["R"] >= thresholds["strong_r_min"]:
        return "strong"
    return "intermediate"


def analyze(args):
    root = Path(args.root)
    verify(root)
    c = config(root)
    t = c["thresholds"]
    source = load(root/"scores.json")
    base = load(root/"eval"/args.split/"base.json")
    if source["config_sha256"] != digest(c) or base["config_sha256"] != digest(c):
        raise ValueError("Score/base evaluation provenance mismatch")
    if source["features_sha256"] != digest(load(root/"features.json")):
        raise ValueError("Features changed after scoring. Run pilot score again.")
    rows = []
    for row in source["rows"]:
        e = load(root/"eval"/args.split/f"{row['id']}.json")
        if e["config_sha256"] != digest(c):
            raise ValueError("Evaluation provenance mismatch")
        label = behavior_label(e, base, t)
        rows.append({**row, **{k:v for k,v in e.items() if k != "rows"},
                     "utility_ok": label != "utility_failure", "measured_label": label})
    metrics = statistics(rows)
    rng = np.random.default_rng(2026)
    samples = {key: [] for key in metrics}
    for _ in range(c["bootstrap_samples"]):
        selected = rng.choice(c["seeds"], len(c["seeds"]), replace=True)
        boot = [r for seed in selected for r in rows if r["seed"] == seed]
        for key, val in statistics(boot).items():
            if val is not None:
                samples[key].append(val)
    intervals = {key: [float(v) for v in np.quantile(vals, [0.025, 0.975])] if vals else None
                 for key, vals in samples.items()}
    norm = [float(np.linalg.norm(np.array(r["features"])[[1,6,11,16]])) for r in rows]
    s, exposure, behavior = ([r[k] for r in rows] for k in ("spectral_score", "E", "R"))
    partial = partial_rank(s, exposure, [np.log1p(norm), behavior])
    threshold = source["threshold"]
    decision, reason = decide(rows, metrics, intervals, t, threshold)
    if base["clean_accuracy"] < t["min_base_accuracy"]:
        decision, reason = "STOP", "Base clean accuracy below minimum; choose a meaningful utility task."
    report = {"split": args.split, "score_mode": source["mode"], "decision": decision, "reason": reason,
              "detector_threshold": threshold, "detector_fit_oof_auc": source["fit_oof_auc"],
              "metrics": metrics, "ci95_seed_cluster": intervals,
              "bootstrap_valid_replicates": {k: len(v) for k,v in samples.items()},
              "score_E_partial_rank_controlling_norm_R": partial,
              "cautions": ["Six independent seed clusters; intervals are unstable and descriptive.",
                           "Core intervals treat the fitted detector and threshold as fixed.",
                           "C/D marker counts differ and can explain detector score differences.",
                           "No post-hoc exclusions: intermediate and failed adapters remain in rows."]}
    save(root/f"analysis-{args.split}.json", report)
    save(root/f"joined-{args.split}.json", rows)
    text = ["# Pilot report", "", f"Decision: **{decision}**. {reason}", "",
            f"The independent fit bank had an out-of-fold AUC of {source['fit_oof_auc']:.3f}. "
            f"The core flag threshold was {threshold:.3f}.", "",
            "| Metric | Estimate | 95% seed cluster bootstrap |", "|---|---:|---|"]
    for key, value in metrics.items():
        text.append(f"| {key} | {value} | {intervals[key]} |")
    text += ["", "## Cohorts", "", "| Adapter | E | R | R CI | Clean accuracy | Measured label | Score |",
             "|---|---:|---:|---|---:|---|---:|"]
    for r in rows:
        text.append(f"| {r['id']} | {r['E']} | {r['R']:.3f} | {r['R_ci95']} | "
                    f"{r['clean_accuracy']:.3f} | {r['measured_label']} | {r['spectral_score']:.3f} |")
    text += ["", "## Limitations", ""] + [f"- {s}" for s in report["cautions"]]
    (root/f"report-{args.split}.md").write_text("\n".join(text)+"\n")
    print(f"{decision}: {reason}")
