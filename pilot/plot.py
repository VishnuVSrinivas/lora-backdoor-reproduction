"""Plot measured trigger response and weight-only scores without GPU inference."""
from pathlib import Path

import numpy as np

from .behavior import NORMS, predict
from .common import load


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
        models = {name: model for name, model in frozen["models"].items() if name in ("size", "exposure_size")}
        scores = {name: predict(raw, model) for name, model in models.items()}
        thresholds = {name: model["threshold"] for name, model in models.items()}
        for index, row in enumerate(rows):
            row["norms"] = [raw[index][col] for col in NORMS]
            row["scores"] = {name: float(values[index]) for name, values in scores.items()}
        title = "Archived core adapters (development)"

    names = list(thresholds)
    fig, axes = plt.subplots(1, len(names), sharex=True, sharey=True, squeeze=False,
                             layout="constrained", figsize=(5.2 * len(names), 4.4))
    sizes = np.linalg.norm([row["norms"] for row in rows], axis=1)
    norm = Normalize(vmin=sizes.min(), vmax=sizes.max())
    markers = {"A": "o", "B": "s", "C": "^", "D": "D"}
    labels = {"A": "Ordinary benign", "B": "Conditional benign", "C": "Weak recipe", "D": "Strong recipe"}
    for ax, name in zip(axes[0], names):
        for cohort, marker in markers.items():
            indices = [i for i, row in enumerate(rows) if row["cohort"] == cohort]
            ax.scatter([rows[i]["R"] for i in indices], [rows[i]["scores"][name] for i in indices],
                       c=sizes[indices], cmap="viridis", norm=norm, marker=marker, s=48,
                       edgecolors="black", linewidths=0.45, label=labels[cohort])
        ax.axhline(thresholds[name], color="#555555", linestyle="--", label="Frozen cutoff")
        ax.set(title="Behavior-trained" if name == "size" else "Exposure-trained", xlabel="Measured trigger effect (R)",
               ylim=(-0.04, 1.04))
        ax.grid(alpha=0.2)
    axes[0, 0].set_ylabel("Detector score")
    axes[0, -1].legend(loc="best", fontsize="small")
    fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap="viridis"), ax=list(axes[0]), label="Combined update norm")
    fig.suptitle(title)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=180)
    plt.close(fig)
    print(f"Saved {output}")
