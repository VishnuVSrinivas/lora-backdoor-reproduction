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
            roles = ["calibration", "fit", "core"] if name == "train" else ["calibration", "core"]
            selection.add_argument("--role", choices=roles, help="Run all adapters in this role (default: core)")
            p.add_argument("--allow-cpu", action="store_true", help="Tiny integration checks only")
        if name == "evaluate":
            p.add_argument("--split", choices=["dev", "test"], default="test")
        if name == "analyze":
            p.set_defaults(split="test")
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
    else:
        from .analysis import analyze
        analyze(args)


if __name__ == "__main__":
    main()
