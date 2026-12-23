# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Adam Peichl

import numpy as np
import pytest
from scipy.sparse.linalg import LinearOperator

from tdcpy.optimize._inverse_hessian import (
    DenseInverseHessian, LBFGSInverseHessian, make_inverse_hessian,
)


def random_pairs(n, k, seed=0):
    """ k pairs (s, y) with s^T y > 0, y = A s for a random SPD matrix A """
    rng = np.random.default_rng(seed)
    M = rng.standard_normal((n, n))
    A = M @ M.T + n * np.eye(n)
    S = rng.standard_normal((k, n))
    return [(s, A @ s) for s in S]


def bfgs_reference(H0, pairs):
    """ Textbook BFGS updates of the inverse Hessian starting from H0 """
    H = H0.copy()
    I = np.eye(len(H0))
    for s, y in pairs:
        rho = 1.0 / (s @ y)
        V = I - rho * np.outer(s, y)
        H = V @ H @ V.T + rho * np.outer(s, s)
    return H


@pytest.mark.parametrize("cls", [DenseInverseHessian, lambda n: LBFGSInverseHessian(n, 3)])
def test_starts_as_identity_and_reset(cls):
    n = 4
    H = cls(n)
    assert H.is_identity
    np.testing.assert_array_equal(H.todense(), np.eye(n))
    s, y = random_pairs(n, 1)[0]
    assert H.update(s, y)
    assert not H.is_identity
    H.reset()
    assert H.is_identity
    np.testing.assert_array_equal(H.todense(), np.eye(n))


@pytest.mark.parametrize("cls", [DenseInverseHessian, lambda n: LBFGSInverseHessian(n, 3)])
def test_update_skipped_without_positive_curvature(cls):
    H = cls(3)
    s = np.array([1., 0., 0.])
    assert not H.update(s, -s)
    assert not H.update(s, np.zeros(3))
    assert H.is_identity


def test_dense_matches_reference():
    n = 5
    pairs = random_pairs(n, 7)
    H = DenseInverseHessian(n)
    for s, y in pairs:
        H.update(s, y)
    s0, y0 = pairs[0]
    H0 = (s0 @ y0) / (y0 @ y0) * np.eye(n) # scaled once, before the first update
    np.testing.assert_allclose(H.todense(), bfgs_reference(H0, pairs), rtol=1e-12)


@pytest.mark.parametrize("memory,k", [(10, 7), (3, 7), (1, 4)])
def test_lbfgs_matches_reference(memory, k):
    """ L-BFGS = BFGS applied to the last `memory` pairs from gamma I """
    n = 5
    pairs = random_pairs(n, k)
    H = LBFGSInverseHessian(n, memory)
    for s, y in pairs:
        H.update(s, y)
    kept = pairs[-memory:]
    s_last, y_last = pairs[-1]
    H0 = (s_last @ y_last) / (y_last @ y_last) * np.eye(n)
    np.testing.assert_allclose(H.todense(), bfgs_reference(H0, kept), rtol=1e-10)
    assert len(H.pairs) == min(memory, k)


@pytest.mark.parametrize("make", [DenseInverseHessian, lambda n: LBFGSInverseHessian(n, 4)])
def test_apply_vector_and_matrix(make):
    n = 6
    H = make(n)
    for s, y in random_pairs(n, 5):
        H.update(s, y)
    V = np.random.default_rng(1).standard_normal((n, 3))
    HV = H.apply(V)
    assert HV.shape == (n, 3)
    for j in range(3):
        np.testing.assert_allclose(HV[:, j], H.apply(V[:, j]), rtol=1e-12)
    assert H.apply(V[:, 0]).shape == (n,)


def test_lbfgs_result_is_snapshot_operator():
    n = 4
    H = LBFGSInverseHessian(n, 5)
    pairs = random_pairs(n, 3)
    for s, y in pairs[:2]:
        H.update(s, y)
    op = H.to_result()
    before = op @ np.ones(n)
    H.update(*pairs[2])
    assert isinstance(op, LinearOperator)
    np.testing.assert_array_equal(op @ np.ones(n), before)


def test_factory_and_validation():
    assert isinstance(make_inverse_hessian(3), DenseInverseHessian)
    assert isinstance(make_inverse_hessian(3, memory=5), LBFGSInverseHessian)
    for bad in (0, -1, 2.5):
        with pytest.raises(ValueError):
            LBFGSInverseHessian(3, bad)
