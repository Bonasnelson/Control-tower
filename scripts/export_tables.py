from __future__ import annotations

import argparse
from pathlib import Path
from typing import Sequence

def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Export experiment results to LaTeX/Markdown tables and figures."
    )
    parser.add_argument(
        "--results-dir",
        type=Path,
        required=True,
        help="Directory containing experiment result artifacts.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Destination directory for generated tables and figures.",
    )
    return parser.parse_args(argv)

def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    raise NotImplementedError(
        f"Table export script not yet implemented ({args.results_dir} -> {args.output_dir})."
    )

if __name__ == "__main__":
    main()