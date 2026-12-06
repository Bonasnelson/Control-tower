from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder

PHL_FILES = ('city_payments_fy2017.csv',)
CHI_FILES = ('Payments_20261115.csv',)

PHL_CAT_COLS = (
    'fy', 'fm', 'check_date', 'document_no', 'dept', 'department_title',
    'char_', 'character_title', 'sub_obj', 'vendor_name', 'doc_ref_no_prefix', 'contract_number',
)
CHI_CAT_COLS = (
    'voucher_number', 'check_date', 'department_name', 'department_description',
    'department', 'dept', 'contract_number', 'vendor_name',
)

@dataclass
class ExperienceBatch:
    exp_id: int
    X_train: np.ndarray
    y_train: np.ndarray
    X_test: np.ndarray
    y_test: np.ndarray
    feature_names: Tuple[str, ...] = ()

def _require_csv(raw_dir: str | Path, candidates: Sequence[str]) -> Path:
    p = Path(raw_dir)

    if p.is_file():
        return p
    
    for name in candidates:
        if (p / name).is_file():
            return p / name
        
    raise FileNotFoundError(f'Missing CSV in {p}; expected one of {list(candidates)}')

def decay_factor(decay_type: Optional[str], exp_idx: int, n_exps: int) -> float:
    if decay_type in (None, 'none') or n_exps <= 1:
        return 1.0
    progress = exp_idx / (n_exps - 1)
    if decay_type == 'linear':
        return max(0.0, 1.0 - progress)
    if decay_type == 'exponential':
        return float(np.exp(-5.0 * progress))
    if decay_type == 'instant':
        return 1.0 if exp_idx == 0 else 0.0
    
    raise ValueError(f'Unknown decay_type: {decay_type}')

def preprocess(
    df: pd.DataFrame,
    cat_cols: Sequence[str],
    num_col: str,
    dept_col: str,
    label: str = 'phl',
    tau: int = 10,
    eta: int = 10000,
    seed: int = 1,
) -> Tuple[np.ndarray, np.ndarray, Tuple[str, ...]]:
    row_limit = 238894 if label == 'phl' else (399158 if label == 'chi' else len(df))
    cat_cols = [c for c in cat_cols if c in df.columns]
    data = df.iloc[:row_limit][list(dict.fromkeys([*cat_cols, dept_col, num_col]))].copy()

    if num_col in data.columns:
        s = data[num_col].astype(str).str.strip().str.replace(r'[\$,]', '', regex=True)
        s = s.str.replace(r'^\((.*)\)$', r'-\1', regex=True)
        data[num_col] = pd.to_numeric(s, errors='coerce')
        data = data.dropna(subset=[num_col]).copy()

    for col in dict.fromkeys([*cat_cols, dept_col]):
        data[col] = data[col].fillna('MISSING').astype(str).str.strip().replace({'': 'MISSING'})

    counts = data.loc[data[dept_col] != 'MISSING', dept_col].value_counts()
    if counts.empty:
        raise ValueError(f'No valid departments found in {dept_col} after preprocessing.')
    top_depts = counts.head(tau).index
    top_data = data[data[dept_col].isin(top_depts)]

    samples = pd.concat(
        [g.sample(n=min(len(g), eta), random_state=seed) for _, g in top_data.groupby(dept_col, sort=False)],
        ignore_index=True,
    )
    dept_labels = samples[dept_col].to_numpy()

    drop_ids = {'document_no'} if label == 'phl' else {'voucher_number', 'contract_number'}
    cols_to_encode = [c for c in cat_cols if c.strip().lower().replace(' ', '_') not in drop_ids]

    ct = ColumnTransformer(
        [
            ('cat', OneHotEncoder(sparse_output=False, dtype=np.float32), cols_to_encode),
            ('num', MinMaxScaler(), [num_col]),
        ],
        remainder='drop',
    )
    X = ct.fit_transform(samples).astype(np.float32)

    return X, dept_labels, tuple(str(n) for n in ct.get_feature_names_out())

def inject_anomalies(
    X: np.ndarray,
    rng: np.random.Generator,
    alpha1: int = 10,
    alpha2: int = 10,
) -> np.ndarray:
    n_rows, n_cols = X.shape
    if n_rows == 0 or (alpha1 <= 0 and alpha2 <= 0):
        return np.empty((0, n_cols), dtype=np.float32)

    chunks = []
    if alpha1 > 0:
        dst = X[rng.integers(0, n_rows, size=alpha1)].copy()
        src = X[rng.integers(0, n_rows, size=alpha1)]
        mask = rng.random(dst.shape) < 0.2
        dst[mask] = src[mask]
        chunks.append(dst)

    if alpha2 > 0:
        glob = np.zeros((alpha2, n_cols), dtype=np.float32)
        k = min(5, n_cols)
        for i in range(alpha2):
            glob[i, rng.choice(n_cols, size=k, replace=False)] = 1.0
        chunks.append(glob)

    return np.vstack(chunks).astype(np.float32)

def build_experiences(
    X: np.ndarray,
    dept_labels: np.ndarray,
    feature_names: Tuple[str, ...] = (),
    *,
    n_exps: int = 10,
    decay_dept: Optional[str] = None,
    decay_type: Optional[str] = None,
    eta: int = 10000,
    rho_range: Tuple[float, float] = (0.9, 1.0),
    alpha1: int = 10,
    alpha2: int = 10,
    test_ratio: float = 0.2,
    seed: int = 1,
) -> Iterator[ExperienceBatch]:
    rng = np.random.default_rng(seed)
    depts, counts = np.unique(dept_labels, return_counts=True)
    if decay_dept is None and decay_type not in (None, 'none'):
        decay_dept = str(depts[int(np.argmax(counts))])

    X_depts = {str(d): X[dept_labels == d] for d in depts}
    x_per_exp = eta / n_exps

    for exp_id in range(n_exps):
        train_chunks, test_chunks = [], []
        for dept, x_d in X_depts.items():
            rho = float(rng.uniform(*rho_range))
            scale = decay_factor(decay_type, exp_id, n_exps) if dept == decay_dept else 1.0
            n_take = int(round(rho * x_per_exp * scale))
            if n_take <= 0 or len(x_d) == 0:
                continue
            picked = x_d[rng.choice(len(x_d), size=n_take, replace=len(x_d) < n_take)]
            n_test = max(1, min(len(picked) - 1, int(round(len(picked) * test_ratio)))) if len(picked) > 1 else 0
            train_chunks.append(picked[n_test:])
            if n_test > 0:
                test_chunks.append(picked[:n_test])

        X_train = np.vstack(train_chunks) if train_chunks else np.empty((0, X.shape[1]), dtype=np.float32)
        X_test_norm = np.vstack(test_chunks) if test_chunks else np.empty((0, X.shape[1]), dtype=np.float32)

        anoms = inject_anomalies(X_test_norm if len(X_test_norm) else X_train, rng, alpha1, alpha2)
        X_test = np.vstack([X_test_norm, anoms]) if len(anoms) else X_test_norm
        y_test = np.concatenate([np.zeros(len(X_test_norm), dtype=np.int64), np.ones(len(anoms), dtype=np.int64)])

        if len(X_test) > 0:
            perm = rng.permutation(len(X_test))
            X_test, y_test = X_test[perm], y_test[perm]

        yield ExperienceBatch(
            exp_id=exp_id,
            X_train=X_train,
            y_train=np.zeros(len(X_train), dtype=np.int64),
            X_test=X_test,
            y_test=y_test,
            feature_names=feature_names,
        )

def load_philadelphia(
    raw_dir: str | Path = Path('data') / 'raw',
    n_exps: int = 10,
    seed: int = 1,
    *,
    decay_dept: Optional[str] = None,
    decay_type: Optional[str] = None,
    tau: int = 10,
    eta: int = 10000,
    alpha1: int = 10,
    alpha2: int = 10,
) -> Iterator[ExperienceBatch]:
    df = pd.read_csv(_require_csv(raw_dir, PHL_FILES), low_memory=False)
    dept_col = 'dept' if 'dept' in df.columns else 'department_title'
    num_col = 'transaction_amount' if 'transaction_amount' in df.columns else 'amount'
    X, depts, names = preprocess(df, PHL_CAT_COLS, num_col, dept_col, 'phl', tau=tau, eta=eta, seed=seed)
    
    yield from build_experiences(
        X, depts, names, n_exps=n_exps, decay_dept=decay_dept,
        decay_type=decay_type, eta=eta, alpha1=alpha1, alpha2=alpha2, seed=seed,
    )

def load_chicago(
    raw_dir: str | Path = Path('data') / 'raw',
    n_exps: int = 10,
    seed: int = 1,
    *,
    decay_dept: Optional[str] = None,
    decay_type: Optional[str] = None,
    tau: int = 10,
    eta: int = 10000,
    alpha1: int = 10,
    alpha2: int = 10,
) -> Iterator[ExperienceBatch]:
    df = pd.read_csv(_require_csv(raw_dir, CHI_FILES), low_memory=False)
    col_map = {c.strip().lower(): c for c in df.columns}
    col_map.update({c.strip().lower().replace(' ', '_'): c for c in df.columns})
    dept_col = next(
        (col_map[k] for k in ('department_description', 'department', 'dept', 'department_name') if k in col_map),
        None,
    )
    num_col = next(
        (col_map[k] for k in ('amount', 'transaction_amount', 'total_amount', 'payment_amount') if k in col_map),
        None,
    )
    if dept_col is None or num_col is None:
        raise ValueError(f'Missing Chicago department or amount column in {list(df.columns)}.')

    cat_keys = {c.lower() for c in CHI_CAT_COLS} | {dept_col.strip().lower().replace(' ', '_')}
    cat_cols = [c for c in df.columns if c.strip().lower().replace(' ', '_') in cat_keys]
    X, depts, names = preprocess(df, cat_cols, num_col, dept_col, 'chi', tau=tau, eta=eta, seed=seed)

    yield from build_experiences(
        X, depts, names, n_exps=n_exps, decay_dept=decay_dept,
        decay_type=decay_type, eta=eta, alpha1=alpha1, alpha2=alpha2, seed=seed,
    )