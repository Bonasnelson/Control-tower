from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import Sequence

import torch

from experiments.run_ablations import (
    DEFAULT_SEEDS,
    load_dataset_experiences,
    run_baseline_comparison,
)

def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description='Run 5-seed baseline benchmarks.')
    parser.add_argument('--dataset', '--ds', dest='ds', choices=('philadelphia', 'chicago', 'elliptic'), required=True)
    parser.add_argument('--seeds', type=int, nargs='+', default=list(DEFAULT_SEEDS))
    parser.add_argument('--raw-dir', type=Path, default=Path('data/raw'))
    parser.add_argument('--results-dir', type=Path, default=Path('results'))
    parser.add_argument('--n_epochs', type=int, default=50)
    parser.add_argument('--eta', type=int, default=10000)
    parser.add_argument('--decay-type', choices=('none', 'linear', 'exponential', 'instant'), default='linear')
    return parser.parse_args(argv)

def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    os.makedirs(args.results_dir, exist_ok=True)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    exps_by_seed = {
        s: load_dataset_experiences(
            args.ds, args.raw_dir, seed=s, decay_type=args.decay_type, eta=args.eta
        )
        for s in args.seeds
    }

    summary = run_baseline_comparison(
        exps_by_seed, n_epochs=args.n_epochs, device=device, ds=args.ds, results_dir=args.results_dir
    )
    out_path = args.results_dir / f'{args.ds}_baselines.csv'
    print(f'[saved] {out_path} ({len(summary)} rows)', flush=True)


if __name__ == '__main__':
    main()