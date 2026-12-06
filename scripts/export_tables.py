from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import pandas as pd

HEADER_LABELS: Dict[str, str] = {
    'variant': 'Variant',
    'n_seeds': 'Seeds',
    'auprc': 'AUPRC',
    'recall_at_1pct': 'Recall@1%',
    'alert_volume': 'Alert Vol.',
    'canary_forgetting': 'Forgetting',
    'reason_code_acc': 'Reason Acc.',
}

def _fmt_cell(mean_val: float, std_val: float, sep: str, decimals: int = 3) -> str:
    if pd.isna(mean_val):
        return '-'
    if pd.isna(std_val):
        return f'{mean_val:.{decimals}f}'
    
    return f'{mean_val:.{decimals}f} {sep} {std_val:.{decimals}f}'

def _escape_tex(text: str) -> str:
    return text.replace('_', '\\_').replace('%', '\\%')

def format_summary_df(df: pd.DataFrame, *, sep: str = '+/-', decimals: int = 3) -> pd.DataFrame:
    cols = list(df.columns)
    seen = set()
    out: Dict[str, List[str]] = {}

    for col in cols:
        if col in seen:
            continue
        if col.endswith('_mean'):
            base = col[:-5]
            std_col = f'{base}_std'
            seen.add(col)

            if std_col in cols:
                seen.add(std_col)
                label = HEADER_LABELS.get(base, base)
                out[label] = [
                    _fmt_cell(m, s, sep, decimals)
                    for m, s in zip(df[col].tolist(), df[std_col].tolist())
                ]
                continue

        if col.endswith('_std') and f'{col[:-4]}_mean' in cols:
            continue

        seen.add(col)
        label = HEADER_LABELS.get(col, col)
        out[label] = [str(v) for v in df[col].tolist()]

    return pd.DataFrame(out)

def to_markdown_table(df: pd.DataFrame, decimals: int = 3) -> str:
    fmt = format_summary_df(df, sep='+/-', decimals=decimals)
    headers = list(fmt.columns)
    lines = [
        '| ' + ' | '.join(headers) + ' |',
        '| ' + ' | '.join(['---'] * len(headers)) + ' |',
    ]

    for _, row in fmt.iterrows():
        lines.append('| ' + ' | '.join(str(row[h]) for h in headers) + ' |')

    return '\n'.join(lines) + '\n'

def to_latex_table(df: pd.DataFrame, caption: str = '', decimals: int = 3) -> str:
    fmt = format_summary_df(df, sep='$\\pm$', decimals=decimals)
    headers = list(fmt.columns)
    col_spec = 'l' + 'r' * (len(headers) - 1)
    lines = [
        '\\begin{table}[t]',
        '\\centering',
        f'\\begin{{tabular}}{{{col_spec}}}',
        '\\toprule',
        ' & '.join(_escape_tex(h) for h in headers) + ' \\\\',
        '\\midrule',
    ]

    for _, row in fmt.iterrows():
        cells = [
            _escape_tex(str(row[h])) if i == 0 else str(row[h])
            for i, h in enumerate(headers)
        ]
        lines.append(' & '.join(cells) + ' \\\\')
    lines.extend(['\\bottomrule', '\\end{tabular}'])

    if caption:
        lines.append(f'\\caption{{{_escape_tex(caption)}}}')

    lines.append('\\end{table}')

    return '\n'.join(lines) + '\n'

def export_all_tables(results_dir: Path, out_dir: Path, decimals: int = 3) -> List[Tuple[Path, Path]]:
    results_dir = Path(results_dir)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    exported: List[Tuple[Path, Path]] = []
    for csv_path in sorted(results_dir.glob('*.csv')):
        if csv_path.stem.endswith('_steps'):
            continue
        df = pd.read_csv(csv_path)

        md_path = out_dir / f'{csv_path.stem}.md'
        tex_path = out_dir / f'{csv_path.stem}.tex'
        md_path.write_text(to_markdown_table(df, decimals=decimals), encoding='utf-8')
        tex_path.write_text(
            to_latex_table(df, caption=csv_path.stem.replace('_', ' '), decimals=decimals),
            encoding='utf-8',
        )

        exported.append((md_path, tex_path))

    return exported

def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Export experiment CSVs from results/ to Markdown and LaTeX tables.'
    )

    parser.add_argument('--results-dir', type=Path, default=Path('results'))
    parser.add_argument('--output-dir', type=Path, default=Path('results/tables'))
    parser.add_argument('--decimals', type=int, default=3)

    return parser.parse_args(argv)

def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    exported = export_all_tables(args.results_dir, args.output_dir, decimals=args.decimals)
    print(f'[done] Exported {len(exported)} table pair(s) to {args.output_dir}')

if __name__ == '__main__':
    main()