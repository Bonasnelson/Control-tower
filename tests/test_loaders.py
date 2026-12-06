from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.data.elliptic import build_elliptic, load_elliptic
from src.data.loaders import (
    build_experiences,
    load_chicago,
    load_philadelphia,
    preprocess,
)

@pytest.fixture
def sample_payments() -> pd.DataFrame:
    rng = np.random.default_rng(0)
    n = 80
    depts = rng.choice(['D1', 'D2', 'D3', 'D4'], size=n)
    return pd.DataFrame(
        {
            'dept': depts,
            'char_': rng.choice(['C1', 'C2', 'C3'], size=n),
            'vendor_name': rng.choice(['V1', 'V2', 'V3', 'V4'], size=n),
            'document_no': [f'DOC-{i}' for i in range(n)],
            'transaction_amount': rng.uniform(50.0, 5000.0, size=n).round(2),
        }
    )

def test_experiences_shapes_and_injection_counts(sample_payments: pd.DataFrame) -> None:
    X, depts, names = preprocess(
        sample_payments, ['dept', 'char_', 'vendor_name', 'document_no'],
        'transaction_amount', 'dept', label='phl', tau=10, eta=100, seed=1,
    )
    batches = list(
        build_experiences(X, depts, names, n_exps=10, eta=100, alpha1=5, alpha2=7, seed=1)
    )
    assert len(batches) == 10
    for idx, b in enumerate(batches):
        assert b.exp_id == idx
        assert b.X_train.shape[1] == X.shape[1] == len(b.feature_names)
        assert b.X_test.shape[1] == X.shape[1]
        assert np.all(b.y_train == 0)
        assert int(b.y_test.sum()) == 12

@pytest.mark.parametrize('decay_type', ['linear', 'exponential', 'instant'])
def test_target_department_decay(sample_payments: pd.DataFrame, decay_type: str) -> None:
    X, depts, names = preprocess(
        sample_payments, ['dept', 'char_', 'vendor_name'],
        'transaction_amount', 'dept', label='phl', tau=10, eta=100, seed=1,
    )
    batches = list(
        build_experiences(
            X, depts, names, n_exps=10, decay_dept='D1',
            decay_type=decay_type, eta=200, alpha1=0, alpha2=0, seed=1,
        )
    )
    d1_col = names.index('cat__dept_D1')
    d1_train_counts = [int((b.X_train[:, d1_col] == 1.0).sum()) for b in batches]
    assert d1_train_counts[0] > 0
    assert d1_train_counts[-1] <= 1
    if decay_type == 'instant':
        assert all(c == 0 for c in d1_train_counts[1:])

def test_elliptic_and_missing_files(tmp_path: Path) -> None:
    feat = pd.DataFrame([[i, (i % 49) + 1, 0.1, 0.2, 0.3] for i in range(1, 99)])
    cls = pd.DataFrame({'txId': range(1, 99), 'class': ['1' if i % 2 else '2' for i in range(1, 99)]})
    steps = list(build_elliptic(feat, cls, include_edges=False))
    assert len(steps) == 49
    assert steps[0].X.shape == (2, 3)

    with pytest.raises(FileNotFoundError):
        list(load_philadelphia(tmp_path))
    with pytest.raises(FileNotFoundError):
        list(load_chicago(tmp_path))
    with pytest.raises(FileNotFoundError):
        list(load_elliptic(tmp_path))


def test_chicago_currency_parsing_and_empty_dept_guard(tmp_path: Path) -> None:
    df = pd.DataFrame(
        {
            'Voucher Number': [f'V-{i}' for i in range(40)],
            'Check Date': ['01/15/2020'] * 40,
            'Department Name': ['POLICE'] * 20 + ['FIRE'] * 20,
            'Vendor Name': ['ACME'] * 20 + ['BETA'] * 20,
            'Amount': ['$1,250.50' if i % 2 == 0 else '($45.25)' for i in range(40)],
        }
    )
    csv_path = tmp_path / 'Payments_20261115.csv'
    df.to_csv(csv_path, index=False)

    batches = list(load_chicago(tmp_path, n_exps=10, eta=40, alpha1=2, alpha2=2, seed=1))
    assert len(batches) == 10
    assert all(b.X_train.shape[1] == len(b.feature_names) for b in batches)
    assert not any('Voucher Number' in n for n in batches[0].feature_names)

    empty_df = pd.DataFrame({'Department Name': [None, ''], 'Amount': ['$10.00', '$20.00']})
    with pytest.raises(ValueError, match='No valid departments found'):
        preprocess(empty_df, ['Department Name'], 'Amount', 'Department Name', label='chi')