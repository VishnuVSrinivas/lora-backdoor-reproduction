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
            selection.add_argument("--role", choices=["calibration", "fit", "core"],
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
    paper = sub.add_parser("paper-audit", help="Check paper feature and score parity before reporting accuracy")
    paper.add_argument("--root", required=True, help="Root of the reference adapter directories")
    paper.add_argument("--reference", required=True)
    paper.add_argument("--output", required=True)
    paper.add_argument("--rtol", type=float, default=1e-5)
    paper.add_argument("--atol", type=float, default=1e-8)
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
    elif args.command == "plot-followup":
        from .plot import plot_followup
        plot_followup(args)
    elif args.command == "paper-audit":
        from .paper import paper_audit
        paper_audit(args)
    else:
        from .analysis import analyze
        analyze(args)


if __name__ == "__main__":
    main()
