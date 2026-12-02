from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterator, Optional, Tuple

import numpy as np
import pandas as pd

MIN_STEP = 1
MAX_STEP = 49
NUM_FEATURES = 165
LOCAL_FEATURES = 93

FEATURES_FILE = 'elliptic_txs_features.csv'
CLASSES_FILE = 'elliptic_txs_classes.csv'
EDGELIST_FILE = 'elliptic_txs_edgelist.csv'

@dataclass
class EllipticTimestep:
    timestep: int
    X: np.ndarray
    y: np.ndarray
    edge_index: Optional[np.ndarray] = None
    feature_names: Tuple[str, ...] = ()
    tx_ids: Optional[np.ndarray] = None

def _find_elliptic_dir(raw_dir: str | Path, *, require_edges: bool = True) -> Path:
    base = Path(raw_dir)
    required = (FEATURES_FILE, CLASSES_FILE, EDGELIST_FILE) if require_edges else (FEATURES_FILE, CLASSES_FILE)
    for cand in (base, base / 'elliptic', base.parent / 'elliptic'):
        if all((cand / f).is_file() for f in required):
            return cand
    expected = ', '.join(required)
    raise FileNotFoundError(
        f'Missing Elliptic CSV(s) [{expected}] in {base}; place files in data/elliptic/ or data/raw/.'
    )

def _feature_names(num_features: int) -> Tuple[str, ...]:
    if num_features == NUM_FEATURES:
        return tuple(f'local_{i}' for i in range(1, LOCAL_FEATURES + 1)) + tuple(
            f'agg_{i}' for i in range(1, NUM_FEATURES - LOCAL_FEATURES + 1)
        )
    return tuple(f'f_{i}' for i in range(1, num_features + 1))

def _encode_classes(series: pd.Series) -> np.ndarray:
    norm = series.astype(str).str.strip().str.lower()
    return norm.map({'1': 1, '2': 0, 'unknown': -1}).fillna(-1).to_numpy(dtype=np.int64)

def build_elliptic(
    features_df: pd.DataFrame,
    classes_df: pd.DataFrame,
    edgelist_df: Optional[pd.DataFrame] = None,
    *,
    start_step: int = MIN_STEP,
    end_step: int = MAX_STEP,
    include_unknown: bool = True,
    include_edges: bool = True,
) -> Iterator[EllipticTimestep]:
    if not (MIN_STEP <= start_step <= end_step <= MAX_STEP):
        raise ValueError(f'Invalid step range [{start_step}, {end_step}]; expected 1..49')
    if features_df.shape[1] < 3:
        raise ValueError(f'features_df needs >= 3 columns, got {features_df.shape[1]}')

    num_feat = features_df.shape[1] - 2
    feat_names = _feature_names(num_feat)

    feat = features_df.copy()
    feat.columns = ['txId', 'time_step', *feat_names]
    feat['txId'] = feat['txId'].astype(np.int64)
    feat['time_step'] = feat['time_step'].astype(np.int64)

    cls_cols = {str(c).strip().lower(): c for c in classes_df.columns}
    if 'txid' not in cls_cols or 'class' not in cls_cols:
        raise ValueError(f'classes_df must have txId and class columns; got {list(classes_df.columns)}')
    cls = pd.DataFrame(
        {
            'txId': classes_df[cls_cols['txid']].astype(np.int64),
            'label': _encode_classes(classes_df[cls_cols['class']]),
        }
    )

    merged = feat.merge(cls, on='txId', how='left')
    merged['label'] = merged['label'].fillna(-1).astype(np.int64)
    if not include_unknown:
        merged = merged.loc[merged['label'] != -1].reset_index(drop=True)

    step_edges: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}
    if include_edges and edgelist_df is not None and len(edgelist_df) > 0:
        edge_cols = {str(c).strip().lower(): c for c in edgelist_df.columns}
        if 'txid1' not in edge_cols or 'txid2' not in edge_cols:
            raise ValueError(f'edgelist_df must have txId1 and txId2 columns; got {list(edgelist_df.columns)}')
        src = edgelist_df[edge_cols['txid1']].astype(np.int64)
        dst = edgelist_df[edge_cols['txid2']].astype(np.int64)
        tx_step = pd.Series(merged['time_step'].to_numpy(dtype=np.int64), index=merged['txId'].to_numpy(dtype=np.int64))
        s_step, d_step = src.map(tx_step), dst.map(tx_step)
        valid = s_step.notna() & (s_step == d_step)
        if valid.any():
            ev = pd.DataFrame(
                {
                    'step': s_step.loc[valid].to_numpy(dtype=np.int64),
                    'src': src.loc[valid].to_numpy(dtype=np.int64),
                    'dst': dst.loc[valid].to_numpy(dtype=np.int64),
                }
            )
            for st, grp in ev.groupby('step', sort=False):
                step_edges[int(st)] = (grp['src'].to_numpy(dtype=np.int64), grp['dst'].to_numpy(dtype=np.int64))

    grouped = {int(st): grp for st, grp in merged.groupby('time_step', sort=False)}
    feat_cols = list(feat_names)

    for step in range(start_step, end_step + 1):
        grp = grouped.get(step)
        if grp is None or len(grp) == 0:
            yield EllipticTimestep(
                timestep=step,
                X=np.empty((0, num_feat), dtype=np.float32),
                y=np.empty((0,), dtype=np.int64),
                edge_index=np.empty((2, 0), dtype=np.int64) if include_edges and edgelist_df is not None else None,
                feature_names=feat_names,
                tx_ids=np.empty((0,), dtype=np.int64),
            )
            continue

        tx_ids = grp['txId'].to_numpy(dtype=np.int64)
        X = grp[feat_cols].to_numpy(dtype=np.float32)
        y = grp['label'].to_numpy(dtype=np.int64)

        edge_index: Optional[np.ndarray] = None
        if include_edges and edgelist_df is not None:
            pair = step_edges.get(step)
            if pair is None or len(pair[0]) == 0:
                edge_index = np.empty((2, 0), dtype=np.int64)
            else:
                tx_to_idx = {int(tx): idx for idx, tx in enumerate(tx_ids)}
                src_raw, dst_raw = pair
                edge_index = np.vstack(
                    (
                        np.fromiter((tx_to_idx[int(s)] for s in src_raw), dtype=np.int64, count=len(src_raw)),
                        np.fromiter((tx_to_idx[int(d)] for d in dst_raw), dtype=np.int64, count=len(dst_raw)),
                    )
                )

        yield EllipticTimestep(
            timestep=step,
            X=X,
            y=y,
            edge_index=edge_index,
            feature_names=feat_names,
            tx_ids=tx_ids,
        )

def load_elliptic(
    raw_dir: str | Path = Path('data') / 'elliptic',
    start_step: int = MIN_STEP,
    end_step: int = MAX_STEP,
    *,
    include_unknown: bool = True,
    include_edges: bool = True,
) -> Iterator[EllipticTimestep]:
    if not (MIN_STEP <= start_step <= end_step <= MAX_STEP):
        raise ValueError(f'Invalid step range [{start_step}, {end_step}]; expected 1..49')

    elliptic_dir = _find_elliptic_dir(raw_dir, require_edges=include_edges)
    features_df = pd.read_csv(elliptic_dir / FEATURES_FILE, header=None)
    classes_df = pd.read_csv(elliptic_dir / CLASSES_FILE)
    edgelist_df = pd.read_csv(elliptic_dir / EDGELIST_FILE) if include_edges else None

    yield from build_elliptic(
        features_df,
        classes_df,
        edgelist_df,
        start_step=start_step,
        end_step=end_step,
        include_unknown=include_unknown,
        include_edges=include_edges,
    )