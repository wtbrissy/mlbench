import argparse
import json
import sys
from pathlib import Path

import pandas as pd
from .core import benchmark, demo_dataset
from .report import render_html


def main(argv=None):
    p = argparse.ArgumentParser(prog="mlbench")
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument("--demo", choices=["iris", "wine"])
    source.add_argument("--csv", type=Path)
    p.add_argument("--target")
    p.add_argument("--folds", type=int, default=5)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--test-size", type=float, default=0.25)
    p.add_argument("--output", type=Path, default=Path("benchmark.json"))
    p.add_argument("--html", type=Path)
    args = p.parse_args(argv)
    try:
        if args.demo:
            frame, target = demo_dataset(args.demo)
        else:
            if not args.target:
                raise ValueError("--target is required with --csv")
            frame, target = pd.read_csv(args.csv), args.target
        result = benchmark(frame, target, args.seed, args.folds, args.test_size)
        args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
        if args.html:
            args.html.write_text(render_html(result), encoding="utf-8")
        print(f"CV-selected model: {result['selected_model']}; holdout macro F1: {result['holdout']['macro_f1']:.3f}")
        print(f"Report: {args.output}")
        return 0
    except (OSError, ValueError, KeyError, TypeError) as exc:
        print(f"mlbench: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
