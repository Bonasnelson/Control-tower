from __future__ import annotations

import argparse
import csv
import os
from pathlib import Path
import tempfile
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch

from src.data.elliptic import load_elliptic
from src.data.loaders import ExperienceBatch, load_chicago, load_philadelphia
from src.explainability.reason_codes import (
    append_confirmed_normals,
    extract_top_k_reasons,
    suppress_repeat_fp,
)
from src.governance.canary import CanaryEvaluator, CanaryGovernanceManager
from src.models.baselines import (
    Autoencoder,
    fit_reference_stats,
    run_isolation_forest,
    run_jel,
    run_quarterly_retrain,
    run_sel,
    run_sliding_window,
    run_xgboost,
    score_autoencoder,
    train_autoencoder,
)
from src.utils.metrics import (
    compute_alert_volume_at_recall,
    compute_auprc,
    compute_forgetting,
    compute_reason_code_accuracy,
    compute_recall_at_k,
)

DEFAULT_SEEDS: Tuple[int, ...] = (0, 1, 2, 3, 4)
FEEDBACK_BUDGETS: Tuple[int, ...] = (5, 10, 25, 50)
METRIC_COLS: Tuple[str, ...] = (
    'auprc',
    'recall_at_1pct',
    'alert_volume',
    'canary_forgetting',
    'reason_code_acc',
)
STEP_COLS: Tuple[str, ...] = (
    'variant',
    'seed',
    'exp_id',
    'auprc',
    'recall_at_1pct',
    'alert_volume',
    'canary_recall',
    'reason_code_acc',
)

def infer_field_map(feature_names: Sequence[str], num_features: int) -> Dict[str, List[int]]:
    if not feature_names:
        return {f'f_{i}': [i] for i in range(num_features)}
    fmap: Dict[str, List[int]] = {}
    for idx, raw in enumerate(feature_names):
        name = str(raw)
        if name.startswith('cat__'):
            base = name[5:].rsplit('_', 1)[0]
        elif name.startswith('num__'):
            base = name[5:]
        elif '=' in name:
            base = name.split('=', 1)[0]
        else:
            base = name
        fmap.setdefault(base, []).append(idx)
    return fmap

def _elliptic_to_experiences(raw_dir: str | Path, n_exps: int = 10) -> List[ExperienceBatch]:
    steps = list(load_elliptic(raw_dir, include_unknown=False, include_edges=False))
    non_empty = [s for s in steps if len(s.X) > 0]
    if not non_empty:
        return []

    first_x = non_empty[0].X
    x_min = first_x.min(axis=0)
    x_span = np.where((first_x.max(axis=0) - x_min) > 1e-8, first_x.max(axis=0) - x_min, 1.0)
    groups = np.array_split(np.arange(len(non_empty)), n_exps)
    names = non_empty[0].feature_names

    batches: List[ExperienceBatch] = []
    for exp_id, idxs in enumerate(groups):
        if len(idxs) == 0:
            continue
        X_all = np.vstack([non_empty[int(i)].X for i in idxs])
        y_all = np.concatenate([non_empty[int(i)].y for i in idxs])
        X_scaled = np.clip((X_all - x_min) / x_span, 0.0, 1.0).astype(np.float32)

        split = max(1, int(round(len(X_scaled) * 0.7)))
        batches.append(
            ExperienceBatch(
                exp_id=exp_id,
                X_train=X_scaled[:split],
                y_train=y_all[:split],
                X_test=X_scaled[split:],
                y_test=y_all[split:],
                feature_names=names,
            )
        )
    return batches

def load_dataset_experiences(
    ds: str,
    raw_dir: str | Path,
    *,
    seed: int = 0,
    decay_type: Optional[str] = 'linear',
    n_exps: int = 10,
    eta: int = 10000,
) -> List[ExperienceBatch]:
    if ds == 'philadelphia':
        return list(load_philadelphia(raw_dir, n_exps=n_exps, seed=seed, decay_type=decay_type, eta=eta))
    if ds == 'chicago':
        return list(load_chicago(raw_dir, n_exps=n_exps, seed=seed, decay_type=decay_type, eta=eta))
    if ds == 'elliptic':
        return _elliptic_to_experiences(raw_dir, n_exps=n_exps)
    raise ValueError(f'Unknown dataset: {ds}')

def _make_canary(exp: ExperienceBatch) -> Optional[CanaryEvaluator]:
    good = exp.X_test[exp.y_test == 0]
    bad = exp.X_test[exp.y_test == 1]
    if len(good) == 0 or len(bad) == 0:
        return None
    return CanaryEvaluator(good, bad, threshold=0.5)

def _model_scorer(
    out: Mapping[str, Any],
    *,
    mode: str = 'recon',
    calibrate: Optional[str] = 'zscore',
    device: str = 'cpu',
):
    model = out.get('model')
    if isinstance(model, Autoencoder):
        ref = out.get('ref_stats')
        return lambda X: score_autoencoder(
            model, X, mode=mode, ref_stats=ref, calibrate=calibrate, device=device
        )['scores']
    if hasattr(model, 'predict_proba'):
        return lambda X: model.predict_proba(X)[:, 1].astype(np.float32)
    if hasattr(model, 'score_samples'):
        return lambda X: (-model.score_samples(X)).astype(np.float32)
    return lambda X: np.zeros(len(X), dtype=np.float32)

def _proxy_ground_truth_reasons(
    X_train: np.ndarray,
    X_anom: np.ndarray,
    field_map: Mapping[str, Sequence[int]],
) -> List[List[str]]:
    if len(X_anom) == 0 or len(X_train) == 0:
        return []
    centroid = X_train.mean(axis=0, keepdims=True)
    dev = np.abs(X_anom - centroid)
    names = list(field_map.keys())
    field_dev = np.stack([dev[:, idxs].sum(axis=1) for idxs in field_map.values()], axis=1)
    top = np.argmax(field_dev, axis=1)
    return [[names[int(i)]] for i in top]

def _append_step_csv(csv_path: Optional[Path], row: Mapping[str, Any]) -> None:
    if csv_path is None:
        return
    os.makedirs(csv_path.parent, exist_ok=True)
    write_header = not csv_path.is_file() or csv_path.stat().st_size == 0
    with open(csv_path, 'a', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(STEP_COLS))
        if write_header:
            writer.writeheader()
        writer.writerow({k: row.get(k, '') for k in STEP_COLS})
        f.flush()

def _checkpoint_summary(csv_path: Optional[Path], records: Sequence[Mapping[str, Any]]) -> pd.DataFrame:
    summary = aggregate_seed_metrics(records)
    if csv_path is not None:
        os.makedirs(csv_path.parent, exist_ok=True)
        with open(csv_path, 'w', newline='', encoding='utf-8') as f:
            summary.to_csv(f, index=False)
            f.flush()
    return summary

def _make_step_tracker(
    exps: Sequence[ExperienceBatch],
    *,
    ds: str,
    ablation: str,
    variant: str,
    seed: int,
    s_idx: int,
    n_seeds: int,
    mode: str = 'recon',
    calibrate: Optional[str] = 'zscore',
    device: str = 'cpu',
    steps_csv: Optional[Path] = None,
) -> Tuple[Callable[[int, ExperienceBatch, Mapping[str, Any]], None], Callable[[], Dict[str, float]]]:
    field_map = infer_field_map(exps[0].feature_names, exps[0].X_train.shape[1])
    canary = _make_canary(exps[0])
    n_exps = len(exps)

    auprcs: List[float] = []
    recalls: List[float] = []
    vols: List[float] = []
    reason_accs: List[float] = []
    canary_recalls: List[float] = []
    canary_thr: List[Optional[float]] = [None]

    def on_step(exp_idx: int, exp: ExperienceBatch, out: Mapping[str, Any]) -> None:
        scores = np.asarray(out['scores'], dtype=np.float32)
        auprc = compute_auprc(exp.y_test, scores)
        rec = compute_recall_at_k(exp.y_test, scores, fraction=0.01)
        vol = float(compute_alert_volume_at_recall(exp.y_test, scores, target_recall=0.8))
        auprcs.append(auprc)
        recalls.append(rec)
        vols.append(vol)

        c_rec = float('nan')
        if canary is not None:
            scorer = _model_scorer(out, mode=mode, calibrate=calibrate, device=device)
            if canary_thr[0] is None:
                good_scores = np.asarray(scorer(canary.X_good), dtype=np.float32)
                canary_thr[0] = float(np.quantile(good_scores, 0.9)) if len(good_scores) else 0.5
            c_rec = canary.evaluate(scorer, threshold=canary_thr[0])['recall']
            canary_recalls.append(c_rec)

        r_acc = float('nan')
        elem_bce = out.get('elem_bce')
        anom_mask = exp.y_test == 1
        if elem_bce is not None and np.any(anom_mask):
            pred = extract_top_k_reasons(elem_bce[anom_mask], field_map, k=3)
            gt = _proxy_ground_truth_reasons(exp.X_train, exp.X_test[anom_mask], field_map)
            r_acc = compute_reason_code_accuracy(pred, gt)
            reason_accs.append(r_acc)

        _append_step_csv(
            steps_csv,
            {
                'variant': variant,
                'seed': seed,
                'exp_id': exp.exp_id,
                'auprc': auprc,
                'recall_at_1pct': rec,
                'alert_volume': vol,
                'canary_recall': c_rec,
                'reason_code_acc': r_acc,
            },
        )
        print(
            f'[{ds}] Ablation {ablation} ({variant}) | Seed {seed} ({s_idx + 1}/{n_seeds}) '
            f'| Exp {exp_idx + 1}/{n_exps} completed. AUPRC: {auprc:.4f}, Recall@1%: {rec:.4f}, Alerts: {vol:.0f}',
            flush=True,
        )

    def summarize() -> Dict[str, float]:
        metrics = {
            'auprc': float(np.mean(auprcs)) if auprcs else 0.0,
            'recall_at_1pct': float(np.mean(recalls)) if recalls else 0.0,
            'alert_volume': float(np.mean(vols)) if vols else 0.0,
            'canary_forgetting': compute_forgetting(np.asarray(canary_recalls)) if canary_recalls else 0.0,
            'reason_code_acc': float(np.mean(reason_accs)) if reason_accs else float('nan'),
        }
        auprc_val = metrics['auprc']
        rec_val = metrics['recall_at_1pct']
        fgt_val = metrics['canary_forgetting']
        print(
            f'[{ds}] Ablation {ablation} ({variant}) | Seed {seed} ({s_idx + 1}/{n_seeds}) summary '
            f'| AUPRC: {auprc_val:.4f}, Recall@1%: {rec_val:.4f}, Forgetting: {fgt_val:.4f}',
            flush=True,
        )
        return metrics

    return on_step, summarize

def evaluate_outputs(
    exps: Sequence[ExperienceBatch],
    outs: Sequence[Mapping[str, Any]],
    *,
    mode: str = 'recon',
    calibrate: Optional[str] = 'zscore',
    device: str = 'cpu',
) -> Dict[str, float]:
    field_map = infer_field_map(exps[0].feature_names, exps[0].X_train.shape[1])
    canary = _make_canary(exps[0])

    auprcs, recalls, vols, reason_accs, canary_recalls = [], [], [], [], []
    canary_thr: Optional[float] = None

    for exp, out in zip(exps, outs):
        scores = np.asarray(out['scores'], dtype=np.float32)
        auprcs.append(compute_auprc(exp.y_test, scores))
        recalls.append(compute_recall_at_k(exp.y_test, scores, fraction=0.01))
        vols.append(float(compute_alert_volume_at_recall(exp.y_test, scores, target_recall=0.8)))

        if canary is not None:
            scorer = _model_scorer(out, mode=mode, calibrate=calibrate, device=device)
            if canary_thr is None:
                good_scores = np.asarray(scorer(canary.X_good), dtype=np.float32)
                canary_thr = float(np.quantile(good_scores, 0.9)) if len(good_scores) else 0.5
            canary_recalls.append(canary.evaluate(scorer, threshold=canary_thr)['recall'])

        elem_bce = out.get('elem_bce')
        anom_mask = exp.y_test == 1
        if elem_bce is not None and np.any(anom_mask):
            pred = extract_top_k_reasons(elem_bce[anom_mask], field_map, k=3)
            gt = _proxy_ground_truth_reasons(exp.X_train, exp.X_test[anom_mask], field_map)
            reason_accs.append(compute_reason_code_accuracy(pred, gt))

    return {
        'auprc': float(np.mean(auprcs)) if auprcs else 0.0,
        'recall_at_1pct': float(np.mean(recalls)) if recalls else 0.0,
        'alert_volume': float(np.mean(vols)) if vols else 0.0,
        'canary_forgetting': compute_forgetting(np.asarray(canary_recalls)) if canary_recalls else 0.0,
        'reason_code_acc': float(np.mean(reason_accs)) if reason_accs else float('nan'),
    }

def aggregate_seed_metrics(records: Sequence[Mapping[str, Any]]) -> pd.DataFrame:
    df = pd.DataFrame(records)
    rows: List[Dict[str, Any]] = []
    for variant, grp in df.groupby('variant', sort=False):
        row: Dict[str, Any] = {'variant': str(variant), 'n_seeds': int(len(grp))}
        ddof = 1 if len(grp) > 1 else 0
        for col in METRIC_COLS:
            vals = grp[col].dropna().to_numpy(dtype=np.float64)
            row[f'{col}_mean'] = float(np.mean(vals)) if len(vals) else float('nan')
            row[f'{col}_std'] = float(np.std(vals, ddof=ddof)) if len(vals) else float('nan')
        rows.append(row)
    return pd.DataFrame(rows)

def _resolve_paths(results_dir: Optional[Path], ds: str, tag: str) -> Tuple[Optional[Path], Optional[Path]]:
    if results_dir is None:
        return None, None
    os.makedirs(results_dir, exist_ok=True)
    summary_csv = Path(results_dir) / f'{ds}_{tag}.csv'
    steps_csv = Path(results_dir) / f'{ds}_{tag}_steps.csv'
    if steps_csv.is_file():
        steps_csv.unlink()
    return summary_csv, steps_csv

def run_baseline_comparison(
    exps_by_seed: Mapping[int, Sequence[ExperienceBatch]],
    *,
    n_epochs: int = 50,
    device: str = 'cpu',
    ds: str = 'dataset',
    results_dir: Optional[Path] = None,
) -> pd.DataFrame:
    summary_csv, steps_csv = _resolve_paths(results_dir, ds, 'baselines')
    records: List[Dict[str, Any]] = []
    seed_items = list(exps_by_seed.items())
    n_seeds = len(seed_items)

    for s_idx, (seed, exps) in enumerate(seed_items):
        has_labels = any(len(np.unique(exp.y_train[(exp.y_train == 0) | (exp.y_train == 1)])) >= 2 for exp in exps)
        runners = [
            ('sel', lambda ex, cb: run_sel(ex, seed=seed, n_epochs=n_epochs, device=device, on_step=cb)),
            ('jel', lambda ex, cb: run_jel(ex, seed=seed, n_epochs=n_epochs, device=device, on_step=cb)),
            ('sliding_window', lambda ex, cb: run_sliding_window(ex, seed=seed, n_epochs=n_epochs, device=device, on_step=cb)),
            ('quarterly_retrain', lambda ex, cb: run_quarterly_retrain(ex, seed=seed, n_epochs=n_epochs, device=device, on_step=cb)),
            ('isolation_forest', lambda ex, cb: run_isolation_forest(ex, seed=seed, on_step=cb)),
        ]
        if has_labels:
            runners.append(('xgboost', lambda ex, cb: run_xgboost(ex, seed=seed, on_step=cb)))

        for name, fn in runners:
            on_step, summarize = _make_step_tracker(
                exps, ds=ds, ablation='baselines', variant=name, seed=seed,
                s_idx=s_idx, n_seeds=n_seeds, device=device, steps_csv=steps_csv,
            )
            fn(exps, on_step)
            records.append({'variant': name, 'seed': seed, **summarize()})
            _checkpoint_summary(summary_csv, records)

    return _checkpoint_summary(summary_csv, records)

def run_ablation_2_scoring(
    exps_by_seed: Mapping[int, Sequence[ExperienceBatch]],
    *,
    n_epochs: int = 50,
    device: str = 'cpu',
    ds: str = 'dataset',
    results_dir: Optional[Path] = None,
) -> pd.DataFrame:
    summary_csv, steps_csv = _resolve_paths(results_dir, ds, 'ablation2_scoring')
    records: List[Dict[str, Any]] = []
    seed_items = list(exps_by_seed.items())
    n_seeds = len(seed_items)

    for s_idx, (seed, exps) in enumerate(seed_items):
        for mode in ('recon', 'surprisal', 'latent', 'fused'):
            on_step, summarize = _make_step_tracker(
                exps, ds=ds, ablation='2', variant=mode, seed=seed,
                s_idx=s_idx, n_seeds=n_seeds, mode=mode, device=device, steps_csv=steps_csv,
            )
            run_sliding_window(exps, seed=seed, n_epochs=n_epochs, mode=mode, device=device, on_step=on_step)
            records.append({'variant': mode, 'seed': seed, **summarize()})
            _checkpoint_summary(summary_csv, records)

    return _checkpoint_summary(summary_csv, records)

def run_ablation_5_feedback(
    exps_by_seed: Mapping[int, Sequence[ExperienceBatch]],
    *,
    budgets: Sequence[int] = FEEDBACK_BUDGETS,
    n_epochs: int = 50,
    device: str = 'cpu',
    ds: str = 'dataset',
    results_dir: Optional[Path] = None,
) -> pd.DataFrame:
    summary_csv, steps_csv = _resolve_paths(results_dir, ds, 'ablation5_feedback')
    records: List[Dict[str, Any]] = []
    configs = [('feedback_off', 0)] + [(f'feedback_on_b{b}', int(b)) for b in budgets]
    seed_items = list(exps_by_seed.items())
    n_seeds = len(seed_items)

    for s_idx, (seed, exps) in enumerate(seed_items):
        for name, budget in configs:
            on_step, summarize = _make_step_tracker(
                exps, ds=ds, ablation='5', variant=name, seed=seed,
                s_idx=s_idx, n_seeds=n_seeds, mode='fused', device=device, steps_csv=steps_csv,
            )
            buffer: Optional[Dict[str, np.ndarray]] = None
            for exp_idx, exp in enumerate(exps):
                train_x = (
                    np.vstack([exp.X_train, buffer['X']])
                    if (budget > 0 and buffer is not None and len(buffer['X']) > 0)
                    else exp.X_train
                )
                torch.manual_seed(seed + exp.exp_id)
                model = train_autoencoder(
                    Autoencoder(train_x.shape[1]), train_x, n_epochs=n_epochs, device=device, seed=seed + exp.exp_id
                )
                ref = fit_reference_stats(model, train_x, device=device)
                scored = score_autoencoder(model, exp.X_test, mode='fused', ref_stats=ref, device=device)

                if budget > 0 and buffer is not None and len(buffer['X']) > 0:
                    scored['scores'] = suppress_repeat_fp(
                        scored['scores'], exp.X_test, buffer['X'], discount=0.5, similarity_threshold=0.95
                    )

                if budget > 0 and len(exp.X_test) > 0:
                    top_k = min(budget, len(exp.X_test))
                    top_idx = np.argsort(-scored['scores'], kind='stable')[:top_k]
                    buffer = append_confirmed_normals(buffer, exp.X_test[top_idx], exp.y_test[top_idx], max_size=500)

                scored.update({'exp_id': exp.exp_id, 'model': model, 'ref_stats': ref})
                on_step(exp_idx, exp, scored)

            records.append({'variant': name, 'seed': seed, **summarize()})
            _checkpoint_summary(summary_csv, records)

    return _checkpoint_summary(summary_csv, records)

def run_ablation_7_calibration(
    exps_by_seed: Mapping[int, Sequence[ExperienceBatch]],
    *,
    n_epochs: int = 50,
    device: str = 'cpu',
    ds: str = 'dataset',
    results_dir: Optional[Path] = None,
) -> pd.DataFrame:
    summary_csv, steps_csv = _resolve_paths(results_dir, ds, 'ablation7_calibration')
    records: List[Dict[str, Any]] = []
    seed_items = list(exps_by_seed.items())
    n_seeds = len(seed_items)

    for s_idx, (seed, exps) in enumerate(seed_items):
        for label, cal in (('calibration_off', 'none'), ('calibration_on', 'rank')):
            on_step, summarize = _make_step_tracker(
                exps, ds=ds, ablation='7', variant=label, seed=seed,
                s_idx=s_idx, n_seeds=n_seeds, mode='fused', calibrate=cal, device=device, steps_csv=steps_csv,
            )
            run_sliding_window(
                exps, seed=seed, n_epochs=n_epochs, mode='fused', calibrate=cal, device=device, on_step=on_step
            )
            records.append({'variant': label, 'seed': seed, **summarize()})
            _checkpoint_summary(summary_csv, records)

    return _checkpoint_summary(summary_csv, records)

def run_ablation_8_canary(
    exps_by_seed: Mapping[int, Sequence[ExperienceBatch]],
    *,
    max_recall_drop: float = 0.05,
    n_epochs: int = 50,
    device: str = 'cpu',
    ds: str = 'dataset',
    results_dir: Optional[Path] = None,
) -> pd.DataFrame:
    summary_csv, steps_csv = _resolve_paths(results_dir, ds, 'ablation8_canary')
    records: List[Dict[str, Any]] = []
    seed_items = list(exps_by_seed.items())
    n_seeds = len(seed_items)

    for s_idx, (seed, exps) in enumerate(seed_items):
        canary = _make_canary(exps[0])
        for label, enable_canary in (('canary_off', False), ('canary_on', True)):
            on_step, summarize = _make_step_tracker(
                exps, ds=ds, ablation='8', variant=label, seed=seed,
                s_idx=s_idx, n_seeds=n_seeds, mode='recon', device=device, steps_csv=steps_csv,
            )
            with tempfile.TemporaryDirectory() as ckpt_dir:
                manager = (
                    CanaryGovernanceManager(ckpt_dir, canary, max_recall_drop=max_recall_drop)
                    if (enable_canary and canary is not None)
                    else None
                )
                thr: Optional[float] = None
                for exp_idx, exp in enumerate(exps):
                    torch.manual_seed(seed + exp.exp_id)
                    model = train_autoencoder(
                        Autoencoder(exp.X_train.shape[1]), exp.X_train, n_epochs=n_epochs, device=device, seed=seed + exp.exp_id
                    )
                    ref = fit_reference_stats(model, exp.X_train, device=device)
                    if manager is not None and canary is not None:
                        sfn = lambda X, m=model, r=ref: score_autoencoder(m, X, mode='recon', ref_stats=r, device=device)['scores']
                        if thr is None:
                            thr = float(np.quantile(sfn(canary.X_good), 0.9))
                        manager.evaluate_and_commit(model, f'exp_{exp.exp_id}', score_fn=sfn, threshold=thr)

                    scored = score_autoencoder(model, exp.X_test, mode='recon', ref_stats=ref, device=device)
                    scored.update({'exp_id': exp.exp_id, 'model': model, 'ref_stats': ref})
                    on_step(exp_idx, exp, scored)

            records.append({'variant': label, 'seed': seed, **summarize()})
            _checkpoint_summary(summary_csv, records)

    return _checkpoint_summary(summary_csv, records)

def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description='Run DriftLedger baselines and ablations (2, 5, 7, 8).')
    parser.add_argument(
        '--ablation',
        choices=('baselines', '2', '5', '7', '8', 'all'),
        required=True,
        help='Study to run.',
    )
    parser.add_argument(
        '--dataset',
        '--ds',
        dest='ds',
        choices=('philadelphia', 'chicago', 'elliptic'),
        default='philadelphia',
    )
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

    studies = ['baselines', '2', '5', '7', '8'] if args.ablation == 'all' else [args.ablation]
    dispatch = {
        'baselines': (
            'baselines',
            lambda: run_baseline_comparison(
                exps_by_seed, n_epochs=args.n_epochs, device=device, ds=args.ds, results_dir=args.results_dir
            ),
        ),
        '2': (
            'ablation2_scoring',
            lambda: run_ablation_2_scoring(
                exps_by_seed, n_epochs=args.n_epochs, device=device, ds=args.ds, results_dir=args.results_dir
            ),
        ),
        '5': (
            'ablation5_feedback',
            lambda: run_ablation_5_feedback(
                exps_by_seed, n_epochs=args.n_epochs, device=device, ds=args.ds, results_dir=args.results_dir
            ),
        ),
        '7': (
            'ablation7_calibration',
            lambda: run_ablation_7_calibration(
                exps_by_seed, n_epochs=args.n_epochs, device=device, ds=args.ds, results_dir=args.results_dir
            ),
        ),
        '8': (
            'ablation8_canary',
            lambda: run_ablation_8_canary(
                exps_by_seed, n_epochs=args.n_epochs, device=device, ds=args.ds, results_dir=args.results_dir
            ),
        ),
    }

    for key in studies:
        tag, fn = dispatch[key]
        summary = fn()
        out_path = args.results_dir / f'{args.ds}_{tag}.csv'
        print(f'[saved] {out_path} ({len(summary)} rows)', flush=True)

if __name__ == '__main__':
    main()