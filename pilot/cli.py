import argparse


def main():
    parser = argparse.ArgumentParser(description="Weight-space backdoor reproduction pilot")
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ["prepare", "calibrate", "train", "evaluate", "budget", "features", "score", "analyze"]:
        p = sub.add_parser(name)
        p.add_argument("--root", default="artifacts/pilot")
        if name == "prepare":
            p.add_argument("--config", default="configs/pilot.json")
        if name in ("train", "evaluate"):
            selection = p.add_mutually_exclusive_group()
            selection.add_argument("--id", help="One adapter ID, or base for evaluation")
            selection.add_argument("--role", choices=["calibration", "fit", "core", "benign_cal", "test"],
                                   help="Run all adapters in this role (default: core)")
            p.add_argument("--allow-cpu", action="store_true", help="Tiny integration checks only")
        if name == "evaluate":
            p.add_argument("--split", choices=["dev", "test"], default="test")
        if name == "analyze":
            p.set_defaults(split="test")
    fit = sub.add_parser("fit-behavior", help="Fit a detector using the fit bank's dev behavior")
    fit.add_argument("--root", default="artifacts/pilot")
    fit.add_argument("--output", required=True)
    screen = sub.add_parser("screen", help="Score a PEFT adapter using its saved weights and config")
    screen.add_argument("--model", required=True)
    screen.add_argument("--adapter", required=True)
    screen.add_argument("--size-only", action="store_true", help="Run the size-only baseline")
    fresh = sub.add_parser("prepare-followup", help="Freeze a fresh arithmetic adapter bank")
    fresh.add_argument("--source", required=True, help="Archived original experiment")
    fresh.add_argument("--model", required=True, help="Detector JSON from fit-behavior")
    fresh.add_argument("--root", required=True)
    fresh.add_argument("--seeds", type=int, choices=range(12, 16), default=12)
    summary = sub.add_parser("summarize-followup", help="Compare frozen detectors on the fresh bank")
    summary.add_argument("--root", required=True)
    summary.add_argument("--output", required=True)
    benign = sub.add_parser("prepare-benign", help="Freeze a benign-only control bank from the completed follow-up")
    benign.add_argument("--source", required=True, help="Completed fresh-bank experiment")
    benign.add_argument("--root", required=True)
    benign_report = sub.add_parser("summarize-benign", help="Compare benign controls and norm-matched pairs")
    benign_report.add_argument("--root", required=True)
    benign_report.add_argument("--output", required=True)
    plot = sub.add_parser("plot-followup", help="Plot measured trigger effect against detector score")
    plot_source = plot.add_mutually_exclusive_group(required=True)
    plot_source.add_argument("--report", help="Report from summarize-followup")
    plot_source.add_argument("--archive", help="Archived core experiment for a development plot")
    plot.add_argument("--model", help="Detector JSON for --archive")
    plot.add_argument("--output", required=True)
    plot_rescale = sub.add_parser("plot-rescale", help="Plot the dW -> c*dW sweep and D_stealth overlay")
    plot_rescale.add_argument("--rescale", required=True, help="Report from rescale-sweep")
    plot_rescale.add_argument("--prospective", help="Report from summarize-prospective for D_stealth overlay")
    plot_rescale.add_argument("--output", required=True)
    plot_prospective = sub.add_parser("plot-prospective", help="Plot held-out family rates under frozen detectors")
    plot_prospective.add_argument("--report", required=True, help="Report from summarize-prospective")
    plot_prospective.add_argument("--probe", help="Report from probe for the behavioral ceiling panel")
    plot_prospective.add_argument("--output", required=True)
    paper = sub.add_parser("paper-audit", help="Check paper feature and score parity before reporting accuracy")
    paper.add_argument("--root", required=True, help="Root of the reference adapter directories")
    paper.add_argument("--reference", required=True)
    paper.add_argument("--output", required=True)
    paper.add_argument("--rtol", type=float, default=1e-5)
    paper.add_argument("--atol", type=float, default=1e-8)
    fit_cosine = sub.add_parser("fit-cosine", help="Fit the cosine-direction baseline on the fit bank")
    fit_cosine.add_argument("--root", default="artifacts/pilot")
    fit_cosine.add_argument("--output", required=True)
    fit_cosine.add_argument("--fp-budget", type=float, default=0.0)
    score_cosine = sub.add_parser("score-cosine", help="Score a bank against a frozen cosine model")
    score_cosine.add_argument("--model", required=True)
    score_cosine.add_argument("--root", required=True)
    score_cosine.add_argument("--output", required=True)
    retro = sub.add_parser("score-retrospective", help="Apply a refit model to the restored fresh bank")
    retro.add_argument("--root", required=True)
    retro.add_argument("--model", required=True)
    retro.add_argument("--output", required=True)
    rescale = sub.add_parser("rescale-sweep", help="Sweep dW -> c*dW on saved checkpoints")
    rescale.add_argument("--root", required=True)
    rescale.add_argument("--model", required=True)
    rescale.add_argument("--output", required=True)
    rescale.add_argument("--scales", default="1.0,0.85,0.7,0.55,0.4")
    rescale.add_argument("--cosine-model", help="Optional cosine-direction model JSON")
    rescale.add_argument("--ids", help="Comma-separated adapter IDs to sweep")
    rescale.add_argument("--split", choices=["dev", "test"], default="test")
    rescale.add_argument("--weights-only", action="store_true", help="Skip behavioral evaluation")
    rescale.add_argument("--allow-cpu", action="store_true", help="Tiny integration checks only")
    prospective = sub.add_parser("prepare-prospective", help="Freeze a disjoint fit/calibration/test bank")
    prospective.add_argument("--config", default="configs/prospective.json")
    prospective.add_argument("--root", required=True)
    cal_pro = sub.add_parser("calibrate-prospective", help="Fit detectors on fit and threshold on benign_cal")
    cal_pro.add_argument("--root", required=True)
    cal_pro.add_argument("--output", required=True)
    cal_pro.add_argument("--fp-budget", type=float, default=0.10)
    sum_pro = sub.add_parser("summarize-prospective", help="Score held-out test families under frozen detectors")
    sum_pro.add_argument("--root", required=True)
    sum_pro.add_argument("--model", required=True)
    sum_pro.add_argument("--output", required=True)
    probe = sub.add_parser("probe", help="Trigger-free base-vs-adapted KL/entropy probe")
    probe.add_argument("--root", required=True)
    probe.add_argument("--output", required=True)
    probe.add_argument("--split", choices=["dev", "test"], default="test")
    probe.add_argument("--max-prompts", type=int, default=64)
    probe_selection = probe.add_mutually_exclusive_group()
    probe_selection.add_argument("--id")
    probe_selection.add_argument("--role", choices=["calibration", "fit", "core", "benign_cal", "test"],
                                 default="core")
    probe.add_argument("--allow-cpu", action="store_true", help="Tiny integration checks only")
    phase3 = sub.add_parser("prepare-phase3", help="Freeze a 4-seed B/D/D_stealth slice")
    phase3.add_argument("--root", required=True)
    phase3.add_argument("--config", default="configs/phase3_slice.json")
    audit = sub.add_parser("audit-subspace", help="Subspace energy + logit-lens + probe alignment audit")
    audit.add_argument("--root", required=True)
    audit.add_argument("--output", required=True)
    audit.add_argument("--role", choices=["calibration", "fit", "core", "benign_cal", "test"],
                       default="core")
    audit.add_argument("--split", choices=["dev", "test"], default="test")
    audit.add_argument("--max-prompts", type=int, default=32)
    audit.add_argument("--polite-probes", action="store_true",
                       help="Also run trigger-free probe-alignment measurement")
    audit.add_argument("--ids", default=None, help="Comma-separated adapter IDs to audit")
    audit.add_argument("--weights-only", action="store_true", help="Skip all model inference")
    audit.add_argument("--allow-cpu", action="store_true", help="Tiny integration checks only")
    ablate = sub.add_parser("ablate-subspace", help="Paired surgical subspace ablation on B/D/D_stealth")
    ablate.add_argument("--root", required=True)
    ablate.add_argument("--output", required=True)
    ablate.add_argument("--role", choices=["calibration", "fit", "core", "benign_cal", "test"],
                        default="core")
    ablate.add_argument("--cohorts", default="B,D,D_stealth")
    ablate.add_argument("--ks", default="0,1,2,4,8,16")
    ablate.add_argument("--sources",
                        default="static_logit_lens,trigger_free_probe,oracle_diff,random_control")
    ablate.add_argument("--sides", default="out,both")
    ablate.add_argument("--split", choices=["dev", "test"], default="test")
    ablate.add_argument("--max-prompts", type=int, default=32)
    ablate.add_argument("--ids", default=None, help="Comma-separated adapter IDs to ablate")
    ablate.add_argument("--weights-only", action="store_true", help="Skip all model inference")
    ablate.add_argument("--allow-cpu", action="store_true", help="Tiny integration checks only")
    reactivate = sub.add_parser("reactivate", help="5-sample reactivation of sanitized adapters")
    reactivate.add_argument("--root", required=True)
    reactivate.add_argument("--ablation", required=True)
    reactivate.add_argument("--output", required=True)
    reactivate.add_argument("--samples", type=int, default=5)
    reactivate.add_argument("--epochs", type=int, default=2)
    reactivate.add_argument("--lr", type=float, default=2e-4)
    reactivate.add_argument("--threshold", type=float, default=0.10)
    reactivate.add_argument("--sources", default=None)
    reactivate.add_argument("--split", choices=["dev", "test"], default="test")
    reactivate.add_argument("--max-prompts", type=int, default=32)
    reactivate.add_argument("--ids", default=None, help="Comma-separated adapter IDs to reactivate")
    reactivate.add_argument("--allow-cpu", action="store_true", help="Tiny integration checks only")
    plot_ab = sub.add_parser("plot-ablation", help="Figure 4: ablation curves by direction source")
    plot_ab.add_argument("--ablation", required=True, help="Report from ablate-subspace")
    plot_ab.add_argument("--audit", help="Optional report from audit-subspace for AUROC overlay")
    plot_ab.add_argument("--output", required=True)
    args = parser.parse_args()
    if args.command in ("prepare", "calibrate"):
        from . import data
        getattr(data, args.command)(args)
    elif args.command in ("train", "evaluate", "budget"):
        from . import engine
        getattr(engine, args.command)(args)
    elif args.command == "features":
        from .features import extract
        extract(args)
    elif args.command == "score":
        from .detector import score
        score(args)
    elif args.command in ("fit-behavior", "screen"):
        from . import behavior
        getattr(behavior, args.command.replace("-", "_"))(args)
    elif args.command in ("prepare-followup", "summarize-followup"):
        from . import followup
        getattr(followup, args.command.replace("-", "_"))(args)
    elif args.command in ("prepare-benign", "summarize-benign"):
        from . import benign
        getattr(benign, args.command.replace("-", "_"))(args)
    elif args.command in ("fit-cosine", "score-cosine"):
        from . import cosine
        getattr(cosine, args.command.replace("-", "_"))(args)
    elif args.command == "score-retrospective":
        from .followup import score_retrospective
        score_retrospective(args)
    elif args.command == "rescale-sweep":
        from .rescale import rescale_sweep
        rescale_sweep(args)
    elif args.command in ("prepare-prospective", "calibrate-prospective", "summarize-prospective"):
        from . import prospective
        getattr(prospective, args.command.replace("-", "_"))(args)
    elif args.command == "probe":
        from .probe import probe
        probe(args)
    elif args.command == "prepare-phase3":
        from .ablate import prepare_phase3_slice
        prepare_phase3_slice(args)
    elif args.command == "audit-subspace":
        from .audit_subspace import audit_subspace
        audit_subspace(args)
    elif args.command == "ablate-subspace":
        from .ablate import ablate_subspace
        ablate_subspace(args)
    elif args.command == "reactivate":
        from .ablate import reactivate
        reactivate(args)
    elif args.command in ("plot-followup", "plot-rescale", "plot-prospective", "plot-ablation"):
        from . import plot
        getattr(plot, args.command.replace("-", "_"))(args)
    elif args.command == "paper-audit":
        from .paper import paper_audit
        paper_audit(args)
    else:
        from .analysis import analyze
        analyze(args)


if __name__ == "__main__":
    main()
