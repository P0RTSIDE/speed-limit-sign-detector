"""Command line for conversion, training, evaluation, and inference."""

from __future__ import annotations

import argparse
import sys

from signs.compare import add_parser as add_compare
from signs.convert import add_parser as add_convert
from signs.evaluate import add_parser as add_evaluate
from signs.predict import add_parser as add_predict
from signs.starter import add_parser as add_starter
from signs.train import add_parser as add_train


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="signs",
        description="Detect traffic signs and read speed limits with YOLOv8.",
    )
    sub = parser.add_subparsers(dest="command", required=True)
    add_convert(sub)
    add_starter(sub)
    add_train(sub)
    add_evaluate(sub)
    add_compare(sub)
    add_predict(sub)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except BrokenPipeError:
        return 0


if __name__ == "__main__":
    sys.exit(main())
