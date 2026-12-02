from __future__ import annotations

import argparse
from typing import Sequence

SUPPORTED_ABLATIONS: tuple[int, ...] = (2, 5, 7, 8)

def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run ablations (2, 5, 7, 8)."
    )
    parser.add_argument(
        "--ablation",
        type=int,
        choices=SUPPORTED_ABLATIONS,
        required=True,
        help="Ablation ID to execute.",
    )
    return parser.parse_args(argv)

def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    raise NotImplementedError(
        f"Ablation {args.ablation} runner is not yet implemented."
    )

if __name__ == "__main__":
    main()