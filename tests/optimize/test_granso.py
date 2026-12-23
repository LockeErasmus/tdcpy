# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Adam Peichl

import numpy as np
import pytest
from scipy.optimize import Bounds, minimize, rosen, rosen_der

from tdcpy.optimize.bfgs import bfgs_weak_wolfe
from tdcpy.optimize.granso import _steering_dual_qp, granso



def quad(x):
    return x @ x, 2 * x


def ineq(fun, jac, **kw):
    return {"type": "ineq", "fun": fun, "jac": jac, **kw}


def test_unconstrained_matches_bfgs():
    fg = lambda x: (rosen(x), rosen_der(x))
    r = granso(fg, [-1.2, 1.0], jac=True)
    b = bfgs_weak_wolfe(fg, [-1.2, 1.0], jac=True)
    assert r.success and r.nit == b.nit
    assert np.allclose(r.x, b.x) and r.maxcv == 0.0


def test_inequality_smooth():
    # min |x|^2  s.t.  x0 + x1 >= 1, from an infeasible start
    con = ineq(lambda x: x[0] + x[1] - 1, lambda x: np.ones(2))
    r = granso(quad, [3.0, -2.0], jac=True, constraints=con)
    assert r.success and r.maxcv <= 0.0
    assert np.allclose(r.x, [0.5, 0.5], atol=1e-6)


def test_equality():
    # min x0 + x1  s.t.  |x|^2 = 2
    con = {"type": "eq", "fun": lambda x: x @ x - 2, "jac": lambda x: 2 * x}
    r = granso(lambda x: (x.sum(), np.ones(2)), [2.0, 0.5], jac=True, constraints=con)
    assert r.success and r.maxcv <= 1e-6
    assert np.allclose(r.x, [-1.0, -1.0], atol=1e-6)


def test_nonsmooth_objective_with_constraint():
    # min |x0| + 2 |x1|  s.t.  x0 + x1 >= 1  ->  x = (1, 0)
    def fun(x):
        return abs(x[0]) + 2 * abs(x[1]), np.array([np.sign(x[0]), 2 * np.sign(x[1])])
    con = ineq(lambda x: x[0] + x[1] - 1, lambda x: np.ones(2))
    r = granso(fun, [-2.0, 3.0], jac=True, constraints=con)
    assert r.success and r.maxcv <= 0.0
    # the gradient-set test certifies stationarity within evaldist = 1e-4
    assert np.allclose(r.x, [1.0, 0.0], atol=1e-4)
    assert abs(r.fun - 1.0) < 1e-4


def test_steering_lowers_mu():
    # min -x0  s.t.  x0 <= 1: with mu0 = 10 the penalty is unbounded below,
    # so steering must lower mu below 1
    con = ineq(lambda x: 1 - x[0], lambda x: np.array([-1.0, 0.0]))
    fun = lambda x: (-x[0] + x[1] ** 2, np.array([-1.0, 2 * x[1]]))
    r = granso(fun, [2.0, 1.0], jac=True, constraints=con, mu0=10.0)
    assert r.success and r.mu < 1.0
    assert np.allclose(r.x, [1.0, 0.0], atol=1e-4) # within evaldist


@pytest.mark.parametrize("bounds", [[(1, None), (None, -0.5)],
                                    Bounds([1, -np.inf], [np.inf, -0.5])],
                         ids=["pairs", "Bounds"])
def test_bounds_via_minimize(bounds):
    r = minimize(quad, [3.0, -2.0], jac=True, method=granso, bounds=bounds)
    assert r.success
    assert np.allclose(r.x, [1.0, -0.5], atol=1e-6)


def test_constraint_args_and_vector_constraint():
    # two inequalities in one dict: x0 >= a, x1 >= a
    con = ineq(lambda x, a: x - a, lambda x, a: np.eye(2), args=(0.3,))
    r = granso(quad, [-1.0, 2.0], jac=True, constraints=[con])
    assert r.success and np.allclose(r.x, [0.3, 0.3], atol=1e-6)


def test_steering_qp_is_accurate_when_tiny():
    # unconstrained minimiser inside the box, scaled to tiny values
    M = 1e-12 * np.array([[2.0, 0.5], [0.5, 1.0]])
    y_star = np.array([0.25, 0.6])
    y = _steering_dual_qp(M, -M @ y_star, np.zeros(2), np.ones(2))
    assert np.allclose(y, y_star, rtol=1e-8)


def test_callback_stop_and_maxiter():
    con = ineq(lambda x: x[0] + x[1] - 1, lambda x: np.ones(2))

    def cb(intermediate_result):
        assert "maxcv" in intermediate_result and "mu" in intermediate_result
        raise StopIteration

    r = granso(quad, [3.0, -2.0], jac=True, constraints=con, callback=cb)
    assert r.status == 99 and r.nit == 1
    r = granso(quad, [3.0, -2.0], jac=True, constraints=con, maxiter=0)
    assert r.status == 1 and r.nit == 0


def test_input_validation():
    with pytest.raises(ValueError, match="jac"):
        granso(lambda x: x @ x, [1.0])
    with pytest.raises(ValueError, match="'jac'"):
        granso(quad, [1.0], jac=True, constraints={"type": "ineq", "fun": lambda x: x})
    with pytest.raises(ValueError, match="type"):
        granso(quad, [1.0], jac=True,
               constraints={"type": "le", "fun": lambda x: x, "jac": lambda x: 1.0})
