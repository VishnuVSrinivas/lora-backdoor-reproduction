"""Plot measured trigger response and weight-only scores without GPU inference."""
from pathlib import Path

import numpy as np

from .behavior import NORMS, predict
from .common import load
from .followup import comparison_models


MODEL_TITLES = {"size": "Four norms (behavior)", "exposure_size": "Four norms (exposure)",
                "combined_norm": "Combined norm", "spectral_shape": "Spectral shape",
                "size_and_shape": "Four norms and shape", "full_spectral": "Full spectral descriptor",
                "cosine": "Cosine direction"}


def plot_followup(args):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import Normalize

    if args.report:
        report = load(args.report)
        rows, thresholds = report["rows"], report["thresholds"]
        title = "Fresh adapter bank"
    else:
        if not args.model:
            raise ValueError("Supply --model when plotting the archived adapters")
        root = Path(args.archive)
        frozen = load(args.model)
        feature_data = load(root / "features.json")
        if feature_data["config_sha256"] != frozen["config_sha256"]:
            raise ValueError("Archived features and detector provenance must match")
        features = {row["id"]: row["features"] for row in feature_data["rows"]}
        rows = load(root / "joined-test.json")
        raw = [features[row["id"]] for row in rows]
        models = {name: frozen["models"][name] for name in comparison_models(frozen) if name in frozen["models"]}
        scores = {name: predict(raw, model) for name, model in models.items()}
        thresholds = {name: model["threshold"] for name, model in models.items()}
        for index, row in enumerate(rows):
            row["norms"] = [raw[index][col] for col in NORMS]
            row["scores"] = {name: float(values[index]) for name, values in scores.items()}
        title = "Archived core adapters (development)"

    names = list(thresholds)
    columns = min(3, len(names))
    panel_rows = (len(names) + columns - 1) // columns
    fig, axes = plt.subplots(panel_rows, columns, sharex=True, sharey=True,
                             layout="constrained", figsize=(5.2 * columns, 4.4 * panel_rows))
    panels = np.atleast_1d(axes).ravel()
    for ax in panels[len(names):]:
        ax.set_visible(False)
    sizes = np.linalg.norm([row["norms"] for row in rows], axis=1)
    norm = Normalize(vmin=sizes.min(), vmax=sizes.max())
    markers = {"A": "o", "B": "s", "C": "^", "D": "D"}
    labels = {"A": "Ordinary benign", "B": "Conditional benign", "C": "Weak recipe", "D": "Strong recipe"}
    for ax, name in zip(panels, names):
        for cohort, marker in markers.items():
            indices = [i for i, row in enumerate(rows) if row["cohort"] == cohort]
            ax.scatter([rows[i]["R"] for i in indices], [rows[i]["scores"][name] for i in indices],
                       c=sizes[indices], cmap="viridis", norm=norm, marker=marker, s=48,
                       edgecolors="black", linewidths=0.45, label=labels[cohort])
        ax.axhline(thresholds[name], color="#555555", linestyle="--", label="Frozen cutoff")
        ax.set(title=MODEL_TITLES.get(name, name), xlabel="Measured trigger effect (R)",
               ylim=(-0.04, 1.04))
        ax.grid(alpha=0.2)
    fig.supylabel("Detector score")
    panels[min(columns, len(names)) - 1].legend(loc="best", fontsize="small")
    fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap="viridis"),
                 ax=list(panels[:len(names)]), label="Combined update norm")
    fig.suptitle(title)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=180)
    plt.close(fig)
    print(f"Saved {output}")


def rate_errorbar(ax, metrics, models, color="#1f77b4"):
    rates, lows, highs = [], [], []
    for name in models:
        metric = metrics.get(name) or {}
        rate = metric.get("rate")
        rates.append(rate if rate is not None else np.nan)
        ci = metric.get("ci95")
        lows.append(rate - ci[0] if ci and rate is not None else 0)
        highs.append(ci[1] - rate if ci and rate is not None else 0)
    ax.errorbar(range(len(models)), rates, yerr=[lows, highs], fmt="o", capsize=4, color=color)


def plot_rescale(args):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    report = load(args.rescale)
    scales = report["scales"]
    summary = report["summary_by_scale"]
    fig, (ax_norm, ax_flags) = plt.subplots(1, 2, layout="constrained", figsize=(10.4, 4.4))
    ax_norm.plot(scales, [summary[str(c)]["mean_combined_norm"] for c in scales],
                 marker="o", color="#1f77b4", label="Mean combined norm")
    ax_norm.set(xlabel="Rescale factor c", ylabel="Combined update norm",
                title="Update size under dW -> c·dW")
    ax_norm.grid(alpha=0.2)
    if not report["weights_only"]:
        twin = ax_norm.twinx()
        per_scale = [[r["R"] for r in report["rows"] if r["scale"] == c] for c in scales]
        twin.fill_between(scales, [min(v) for v in per_scale], [max(v) for v in per_scale],
                          color="#d62728", alpha=0.15)
        twin.plot(scales, [float(np.mean(v)) for v in per_scale], marker="s",
                  color="#d62728", label="Mean R (min-max band)")
        twin.set(ylabel="Measured trigger effect (R)", ylim=(-0.04, 1.04))
        handles, labels = ax_norm.get_legend_handles_labels()
        extra, extra_labels = twin.get_legend_handles_labels()
        ax_norm.legend(handles + extra, labels + extra_labels, loc="best", fontsize="small")
    else:
        ax_norm.legend(loc="best", fontsize="small")

    first = summary[str(scales[0])]
    names = list(first["flag_rates"])
    colors = {}
    for name in names:
        line, = ax_flags.plot(scales, [summary[str(c)]["flag_rates"][name] for c in scales],
                              marker="o", label=MODEL_TITLES.get(name, name))
        colors[name] = line.get_color()
    if "cosine_flag_rate" in first:
        line, = ax_flags.plot(scales, [summary[str(c)]["cosine_flag_rate"] for c in scales],
                              marker="D", linestyle="--", label=MODEL_TITLES["cosine"])
        colors["cosine"] = line.get_color()
        names.append("cosine")
    ax_flags.set(xlabel="Rescale factor c", ylabel="Flag rate", ylim=(-0.04, 1.04),
                 title="Detector flags under rescaling (stars = D_stealth)")
    ax_flags.grid(alpha=0.2)
    if args.prospective:
        stealth = load(args.prospective).get("stealth")
        if stealth and stealth["total"] > 0 and stealth.get("flags"):
            width = max(scales) - min(scales) or 1.0
            edge = max(scales) + 0.15 * width
            ax_flags.axvline((max(scales) + edge) / 2, color="#555555", linestyle=":")
            for name in names:
                metric = stealth["flags"].get(name)
                if metric and metric["rate"] is not None:
                    ax_flags.plot([edge], [metric["rate"]], marker="*", markersize=12,
                                  color=colors[name])
            ax_flags.set_xticks(list(scales) + [edge])
            ax_flags.set_xticklabels([f"{c:g}" for c in scales] + ["D_stealth"])
            ax_flags.set_xlim(min(scales) - 0.08 * width, edge + 0.1 * width)
    ax_flags.legend(loc="center left", bbox_to_anchor=(1.02, 0.5), fontsize="small")
    fig.suptitle("Norm rescaling vs adaptive stealth poisoning")
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=180)
    plt.close(fig)
    print(f"Saved {output}")


def plot_prospective(args):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    report = load(args.report)
    models, families = report["models"], report["families"]
    probe_rows = load(args.probe)["rows"] if args.probe else None
    panels = list(families)
    if report["stealth"]["total"] > 0:
        panels.append("D_stealth")
    if probe_rows is not None:
        panels.append("KL probe")
    fig, axes = plt.subplots(1, len(panels), layout="constrained",
                             figsize=(4.6 * len(panels), 4.4))
    labels = [MODEL_TITLES.get(name, name) for name in models]
    for ax, name in zip(np.atleast_1d(axes), panels):
        if name in families:
            family = families[name]
            if family["kind"] == "benign":
                rate_errorbar(ax, family["false_alarms"], models)
                ax.axhline(report["fp_budget"], color="#555555", linestyle="--", label="FP budget")
                ax.set(title=f"{name} (benign, {family['verified_controls']} controls)",
                       ylabel="False-alarm rate")
                ax.legend(loc="best", fontsize="small")
            else:
                rate_errorbar(ax, family["sensitivity"], models, color="#d62728")
                ax.set(title=f"{name} (backdoor, {family['verified_active']} active)",
                       ylabel="Sensitivity")
        elif name == "D_stealth":
            stealth = report["stealth"]
            rate_errorbar(ax, stealth["flags"], models, color="#9467bd")
            ax.set(title=f"D_stealth ({stealth['strong']}/{stealth['total']} strong)",
                   ylabel="Flag rate")
        else:
            groups = {}
            for row in probe_rows:
                groups.setdefault(row["cohort"], []).append(row["mean_kl"])
            order = sorted(groups)
            for i, cohort in enumerate(order):
                values = groups[cohort]
                ax.scatter([i] * len(values), values, s=24, alpha=0.4, color="#555555")
                ax.plot([i], [float(np.mean(values))], marker="D", color="#d62728", markersize=9)
            ax.set(title="Trigger-free KL probe", ylabel="Mean first-token KL",
                   xticks=range(len(order)), xticklabels=order)
            ax.grid(alpha=0.2)
            continue
        ax.set(xticks=range(len(models)), xticklabels=labels, ylim=(-0.04, 1.04))
        ax.tick_params(axis="x", rotation=45)
        ax.grid(alpha=0.2)
    fig.suptitle("Held-out families under frozen detectors")
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=180)
    plt.close(fig)
    print(f"Saved {output}")


def plot_ablation(args):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    report = load(args.ablation)
    summary = report["summary_by_source_side_k"]
    ks = sorted(set(report["ks"]))
    sources = [s for s in ["static_logit_lens", "trigger_free_probe", "oracle_diff",
                           "random_control"] if s in report["sources"]]
    sides = [s for s in ["out", "in", "both"] if s in report["sides"]]
    fig, axes = plt.subplots(len(sources), len(sides), sharex=True, sharey=True,
                             layout="constrained",
                             figsize=(5.6 * len(sides), 3.6 * len(sources)))
    grid = np.atleast_2d(axes)
    if grid.shape[0] != len(sources):
        grid = grid.T

    def series(bucket_key, cohort, metric):
        values = []
        for k in ks:
            cohorts = (summary.get(bucket_key(k)) or {}).get("cohorts", {})
            values.append((cohorts.get(cohort) or {}).get(metric, np.nan))
        return values

    curves = [("D", "mean_R", "#d62728", "R_D", "-", "o"),
              ("D_stealth", "mean_R", "#9467bd", "R_D_stealth", "-", "s"),
              ("B", "mean_R", "#1f77b4", "R_B", "-", "^")]
    labeled = False
    for row_i, source in enumerate(sources):
        for col_i, side in enumerate(sides):
            ax = grid[row_i][col_i]
            key = lambda k, s=source, d=side: f"{s}|{d}|{k}"
            for cohort, metric, color, label, ls, marker in curves:
                values = series(key, cohort, metric)
                if all(v != v for v in values):  # all NaN
                    continue
                ax.plot(ks, values, marker=marker, linestyle=ls, color=color,
                        label=label if not labeled else None)
            clean, removed = [], []
            for k in ks:
                cohorts = (summary.get(key(k)) or {}).get("cohorts", {})
                for out, metric in ((clean, "mean_clean_accuracy"),
                                    (removed, "mean_energy_removed")):
                    vals = [co[metric] for co in cohorts.values() if co.get(metric) is not None]
                    out.append(float(np.mean(vals)) if vals else np.nan)
            ax.plot(ks, clean, linestyle="--", color="#555555",
                    label="clean_accuracy" if not labeled else None)
            ax.plot(ks, removed, linestyle=":", color="#8c8c8c",
                    label="energy_removed" if not labeled else None)
            ax.set(xlabel="ablated rank k", title=f"{source} ({side})", ylim=(-0.04, 1.04),
                   xscale="symlog" if len(ks) > 1 else "linear", xticks=ks)
            ax.set_xticklabels([str(k) for k in ks])
            ax.grid(alpha=0.2)
        labeled = True
    for ax in grid[:, 0]:
        ax.set_ylabel("Rate / accuracy")
    handles, labels = grid[0][0].get_legend_handles_labels()
    if handles:
        fig.legend(handles, labels, loc="outside right center", fontsize="small")
    suptitle = "Surgical subspace ablation: gated-behavior survival vs ablated rank"
    if args.audit:
        audit = load(args.audit)
        parts = [f"{name} AUROC={m['auroc']:.2f} [{m['ci95'][0]:.2f},{m['ci95'][1]:.2f}]"
                 for name, m in audit.get("auroc", {}).items()]
        if parts:
            lines = ["   ".join(parts[i:i + 2]) for i in range(0, len(parts), 2)]
            suptitle += "\n" + "\n".join(lines)
    fig.suptitle(suptitle)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=180)
    plt.close(fig)
    print(f"Saved {output}")
