from __future__ import annotations

import argparse
from typing import Sequence

DEFAULT_SEEDS: tuple[int, ...] = (0, 1, 2, 3, 4)

def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run 5-seed baseline benchmarks."
    )
    parser.add_argument(
        "--dataset",
        choices=("philadelphia", "chicago", "elliptic"),
        required=True,
        help="Target benchmark dataset.",
    )
    parser.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        default=list(DEFAULT_SEEDS),
        help="Random seeds for multi-seed evaluation.",
    )
    return parser.parse_args(argv)

def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    raise NotImplementedError(
        f"Baseline benchmark runner not yet implemented (dataset={args.dataset})."
    )

if __name__ == "__main__":
    main()