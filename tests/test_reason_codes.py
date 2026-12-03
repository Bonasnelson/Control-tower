from __future__ import annotations

import numpy as np
import torch

from src.explainability.reason_codes import (
    aggregate_field_errors,
    append_confirmed_normals,
    extract_top_k_reasons,
    suppress_repeat_fp,
    update_suppression_mask,
)

def test_extract_top_3_reason_codes() -> None:
    field_map = {
        'dept': slice(0, 2),
        'vendor': slice(2, 5),
        'sub_obj': [5, 6],
        'amount': 7,
    }

    single_err = torch.tensor([0.1, 0.2, 0.4, 0.5, 0.6, 0.3, 0.5, 2.1])
    agg, names = aggregate_field_errors(single_err, field_map)
    assert names == ('dept', 'vendor', 'sub_obj', 'amount')
    assert np.allclose(agg, [0.3, 1.5, 0.8, 2.1])
    assert extract_top_k_reasons(single_err, field_map, k=3) == ['amount', 'vendor', 'sub_obj']

    batch_err = np.array(
        [
            [0.1, 0.2, 0.4, 0.5, 0.6, 0.3, 0.5, 2.1],
            [2.0, 1.0, 0.2, 0.2, 0.2, 1.2, 0.3, 0.1],
        ],
        dtype=np.float32,
    )
    reasons = extract_top_k_reasons(batch_err, field_map, k=3)
    assert reasons == [
        ['amount', 'vendor', 'sub_obj'],
        ['dept', 'sub_obj', 'vendor'],
    ]

def test_feedback_score_suppression() -> None:
    scores = np.array([10.0, 8.0, 6.0], dtype=np.float32)
    labels = np.array([0, 1, 0], dtype=np.int64)

    mask = update_suppression_mask(labels, discount=0.4)
    assert np.allclose(mask, [0.4, 1.0, 0.4])
    assert np.allclose(scores * mask, [4.0, 8.0, 2.4])

    normal_bank = np.array([[1.0, 0.0, 0.0]], dtype=np.float32)
    incoming_X = np.array(
        [
            [0.99, 0.01, 0.0],
            [0.0, 1.0, 0.0],
        ],
        dtype=np.float32,
    )
    incoming_scores = np.array([5.0, 5.0], dtype=np.float32)
    suppressed = suppress_repeat_fp(
        incoming_scores, incoming_X, normal_bank, discount=0.5, similarity_threshold=0.9
    )
    assert np.allclose(suppressed, [2.5, 5.0])

def test_append_confirmed_normals_buf() -> None:
    X1 = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]], dtype=np.float32)
    y1 = np.array([0, 1, 0], dtype=np.int64)
    buf = append_confirmed_normals(None, X1, y1)
    assert buf['X'].shape == (2, 2) and buf['X'].dtype == np.float32
    assert np.array_equal(buf['y'], np.array([0, 0], dtype=np.int64))

    X2 = np.array([[7.0, 8.0], [9.0, 10.0]], dtype=np.float32)
    y2 = np.array([0, 0], dtype=np.int64)
    buf = append_confirmed_normals(buf, X2, y2, max_size=3)
    assert buf['X'].shape == (3, 2)
    assert np.allclose(buf['X'], [[5.0, 6.0], [7.0, 8.0], [9.0, 10.0]])
    assert np.all(buf['y'] == 0)