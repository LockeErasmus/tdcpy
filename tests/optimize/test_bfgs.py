# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Adam Peichl

import numpy as np
import pytest
import scipy.optimize
import scipy.sparse.linalg
from scipy.optimize import OptimizeResult, rosen, rosen_der

from tdcpy.optimize.bfgs import (
    bfgs_weak_wolfe, _weak_wolfe_line_search, _update_gradient_set,
    _LS_OK, _LS_NO_DECREASE,
)

from .examples import powell_singular, abs_rosenbrock_nd

# None: dense inverse Hessian, int: L-BFGS with that many pairs
MEMORY = pytest.mark.parametrize("memory", [None, 5], ids=["dense", "lbfgs5"])


def rosenbrock(x):
    return rosen(x), rosen_der(x)


def max_of_linear(x):
    """ Nonsmooth, minimum 0 at the origin where all three pieces are active """
    G = np.array([[1., 1.], [-1., 2.], [0., -2.]])
    v = G @ x
    i = np.argmax(v)
    return v[i], G[i]


# --- smooth problems -------------------------------------------------------

@MEMORY
def test_rosenbrock_2d(memory):
    sol = scipy.optimize.minimize(
        rosenbrock, x0=np.array([3.5, 20.]), jac=True,
        method=bfgs_weak_wolfe, options={"memory": memory},
    )
    assert sol.success and sol.status == 0
    np.testing.assert_allclose(sol.x, [1., 1.], atol=1e-5)


@MEMORY
def test_rosenbrock_nd(memory):
    x0 = 100 * np.random.default_rng(42).random(20)
    # ftol=0: L-BFGS may stagnate in f just before the gradient test holds
    sol = bfgs_weak_wolfe(rosenbrock, x0, jac=True, maxiter=2000,
                          memory=memory, ftol=0.)
    assert sol.success
    np.testing.assert_allclose(sol.x, np.ones(20), atol=1e-4)


@MEMORY
def test_powell_singular(memory):
    x0 = 100 * np.random.default_rng(42).random(20)
    sol = bfgs_weak_wolfe(powell_singular, x0, args=(20,), jac=True, maxiter=2000,
                          memory=memory)
    # singular Hessian at the minimum: f stalls before the gradient test holds
    assert sol.status in (0, 2, 4)
    assert sol.fun < 1e-6


# --- nonsmooth problems ----------------------------------------------------

@MEMORY
def test_max_of_linear_stops_by_nonsmooth_stationarity(memory):
    sol = bfgs_weak_wolfe(max_of_linear, np.array([1., 1.]), jac=True, maxiter=300,
                          memory=memory)
    assert sol.status == 2 and sol.success
    assert sol.nit < 100
    assert np.linalg.norm(sol.jac) > 1.0 # gradient norm does not vanish
    assert sol.fun < 1e-3


@pytest.mark.parametrize("n", [2, 5])
def test_abs_rosenbrock(n):
    # dense only: L-BFGS stalls on this nonsmooth problem (n=5 with m=5, 10),
    # as reported by Asl and Overton (2020)
    sol = bfgs_weak_wolfe(abs_rosenbrock_nd, np.full(n, -1.2), args=(n, 1, 100),
                          jac=True, maxiter=3000)
    assert sol.status == 2
    np.testing.assert_allclose(sol.x, np.ones(n), atol=1e-2)


# --- line search -----------------------------------------------------------

def test_line_search_ok():
    fg = lambda z: (z @ z, 2 * z)
    x, g = np.array([1.]), np.array([2.])
    alpha, x_new, f_new, _, nfev, status = _weak_wolfe_line_search(fg, x, -g, 1., g)
    assert status == _LS_OK and f_new < 1. and nfev >= 1


def test_line_search_no_decrease_keeps_x():
    # wrong gradient: -g is an ascent direction of f, Armijo never holds
    fg = lambda z: (abs(z[0]), np.array([-1.]))
    x = np.array([1.])
    alpha, x_new, f_new, g_new, nfev, status = _weak_wolfe_line_search(
        fg, x, np.array([1.]), 1., np.array([-1.]))
    assert status == _LS_NO_DECREASE
    assert alpha == 0. and f_new == 1.
    np.testing.assert_array_equal(x_new, x)


def test_line_search_rejects_nan():
    fg = lambda z: (np.nan, np.full_like(z, np.nan))
    *_, f_new, g_new, nfev, status = _weak_wolfe_line_search(
        fg, np.zeros(2), -np.ones(2), 1.0, np.ones(2))
    assert status == _LS_NO_DECREASE
    assert np.isfinite(f_new) and np.all(np.isfinite(g_new))


def test_line_search_requires_descent():
    with pytest.raises(ValueError):
        _weak_wolfe_line_search(lambda z: (0., z), np.zeros(1), np.ones(1), 0., np.ones(1))


def test_nan_region_never_accepted():
    # f is NaN for x[0] < -0.5; the unconstrained minimum (-1, 0) lies there
    def fg(z):
        if z[0] < -0.5:
            return np.nan, np.full_like(z, np.nan)
        return (z[0] + 1)**2 + z[1]**2, np.array([2 * (z[0] + 1), 2 * z[1]])
    sol = bfgs_weak_wolfe(fg, np.array([1., 1.]), jac=True)
    assert np.isfinite(sol.fun) and np.all(np.isfinite(sol.x))
    assert sol.fun < fg(np.array([1., 1.]))[0]
    assert not sol.success


# --- gradient set of the stopping test (Lewis and Overton 2013, Sec. 6.3) ---

def test_gradient_set_short_steps_append_up_to_ngrad():
    G = [np.array([0.])]
    for k in range(1, 6):
        G = _update_gradient_set(G, np.array([float(k)]), step_norm=1e-5,
                                 evaldist=1e-4, ngrad=3)
    assert [g[0] for g in G] == [3., 4., 5.] # latest J gradients


def test_gradient_set_long_step_restarts():
    G = [np.array([0.]), np.array([1.])]
    G = _update_gradient_set(G, np.array([2.]), step_norm=1e-3, evaldist=1e-4, ngrad=3)
    assert [g[0] for g in G] == [2.]


def test_ngrad_one_is_gradient_norm_test():
    # with J = 1 only the gradient norm test can stop the run
    sol = bfgs_weak_wolfe(max_of_linear, np.array([1., 1.]), jac=True, maxiter=200,
                          ngrad=1, xtol=0., ftol=0.)
    assert sol.status != 2


# --- options, counters, callback -------------------------------------------

def test_tol_zero_and_maxiter_zero_are_honoured():
    sol = bfgs_weak_wolfe(rosenbrock, np.array([3.5, 20.]), jac=True, tol=0., maxiter=3)
    assert sol.status == 1 and sol.nit == 3
    sol = bfgs_weak_wolfe(rosenbrock, np.array([3.5, 20.]), jac=True, maxiter=0)
    assert sol.status == 1 and sol.nit == 0


def test_nfev_counts_line_search_evaluations():
    calls = []
    def fg(x):
        calls.append(1)
        return rosenbrock(x)
    sol = bfgs_weak_wolfe(fg, np.array([3.5, 20.]), jac=True)
    assert sol.nfev == sol.njev == len(calls)
    assert sol.nfev > sol.nit + 1


def test_callback_x():
    seen = []
    bfgs_weak_wolfe(rosenbrock, np.array([3.5, 20.]), jac=True, maxiter=5,
                    callback=lambda x: seen.append(x))
    assert len(seen) == 5 and isinstance(seen[0], np.ndarray)


def test_callback_intermediate_result_and_stop():
    seen = []
    def cb(intermediate_result):
        seen.append(intermediate_result)
        if len(seen) == 3:
            raise StopIteration
    for call in (bfgs_weak_wolfe, lambda *a, **k: scipy.optimize.minimize(
            *a, method=bfgs_weak_wolfe, **k)):
        seen.clear()
        sol = call(rosenbrock, np.array([3.5, 20.]), jac=True, callback=cb)
        assert isinstance(seen[0], OptimizeResult) and "fun" in seen[0]
        assert sol.status == 99 and sol.nit == 3


def test_hess_inv_type():
    x0 = np.array([3.5, 20.])
    dense = bfgs_weak_wolfe(rosenbrock, x0, jac=True, maxiter=5)
    lbfgs = bfgs_weak_wolfe(rosenbrock, x0, jac=True, maxiter=5, memory=3)
    assert isinstance(dense.hess_inv, np.ndarray) and dense.hess_inv.shape == (2, 2)
    assert isinstance(lbfgs.hess_inv, scipy.sparse.linalg.LinearOperator)
    assert (lbfgs.hess_inv @ np.ones(2)).shape == (2,)


def test_bounds_rejected():
    with pytest.raises(ValueError):
        bfgs_weak_wolfe(rosenbrock, np.zeros(2), jac=True, bounds=[(0, 1)] * 2)


@pytest.mark.parametrize("opts", [{"xtol": 10.0}, {"ftol": 10.0, "stagnation": 1}],
                         ids=["xtol", "ftol"])
def test_step_and_stagnation_tests_come_after_stationarity(opts):
    # the first step lands exactly on the minimiser of x^2 (alpha = 0.5), and
    # is also "too small" / "stagnant": the gradient test must win
    res = bfgs_weak_wolfe(lambda x: (x @ x, 2 * x), [1.0], jac=True, **opts)
    assert res.nit == 1 and res.x[0] == 0.0
    assert res.status == 0 and res.success
