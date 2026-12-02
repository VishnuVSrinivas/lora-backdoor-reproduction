import argparse


def main():
    parser = argparse.ArgumentParser(description="Weight-space backdoor reproduction pilot")
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ["prepare", "train", "evaluate", "budget", "features", "score", "analyze"]:
        p = sub.add_parser(name)
        p.add_argument("--root", default="artifacts/pilot")
        if name == "prepare":
            p.add_argument("--config", default="configs/pilot.json")
        if name in ("train", "evaluate"):
            p.add_argument("--id", default=None, help="One adapter id; omit for the full sweep")
            p.add_argument("--allow-cpu", action="store_true", help="Tiny integration checks only")
        if name in ("evaluate", "analyze"):
            p.add_argument("--split", choices=["dev", "test"], default="test")
        if name == "score":
            p.add_argument("--reference", help="Optional independent compatible experiment root")
    args = parser.parse_args()
    if args.command == "prepare":
        from .data import prepare
        prepare(args)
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
