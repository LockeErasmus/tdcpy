# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Adam Peichl

r"""
Lean BFGS-SQP method for constrained nonsmooth optimization (after GRANSO)
--------------------------------------------------------------------------

A simplified Python implementation of the BFGS-SQP method of Curtis, Mitchell
and Overton [1] for constrained, nonsmooth, nonconvex problems

.. math::

    \min_x f(x) \quad \text{s.t.} \quad c_i(x) \le 0, \; c_e(x) = 0.

It minimises the exact l1 penalty function

.. math::

    \phi(x; \mu) = \mu f(x) + v(x), \qquad
    v(x) = \sum_i \max(c_i(x), 0) + \sum_e |c_e(x)|

with BFGS and a weak Wolfe line search (the same building blocks as
:func:`tdcpy.optimize.bfgs.bfgs_weak_wolfe`). At infeasible points the search
direction comes from a QP that "steers" towards feasibility, lowering the
penalty parameter ``mu`` when needed.

Credits:

    The method is due to Frank E. Curtis, Tim Mitchell and Michael L. Overton;
    please cite [1] if you use it. Their own implementation is GRANSO
    (GRadient-based Algorithm for Non-Smooth Optimization), a MATLAB package,
    Copyright (C) 2016 Tim Mitchell, licensed under the AGPL v3:
    https://gitlab.com/timmitchell/GRANSO. PyGRANSO (https://ncvx.org/) is its
    PyTorch port. This module is not part of GRANSO and is not endorsed by its
    authors. For benchmarks, use the original GRANSO: results obtained here
    do not represent it.

Differences from the paper [1] and from GRANSO:

    - Steering is used only at infeasible points. At feasible points the
      direction is the plain BFGS one; [1] solves the steering QP in every
      iteration.
    - Stationarity is tested on recent gradients of the penalty function
      (Lewis and Overton [2], Sec. 6.3) and on its subdifferential at ``x``
      with near-active constraints relaxed, not with the QP (12) of [1].
    - The last iterate is returned, not the best one found.
    - There are no fallback search directions. After a failed line search the
      inverse Hessian is reset once, then the run stops.
    - Different defaults: ``opt_tol`` 1e-6 (GRANSO: 1e-8), ``viol_ineq_tol`` 0
      (GRANSO 1.6.5: 1e-6), ``c2`` 0.1 (GRANSO: 0.5).
    - BFGS updates are not damped (GRANSO damps them by default).
    - The QPs are solved with scipy.
    - Equality constraints are included, as in GRANSO; [1] states the method
      for inequalities.

References:

    [1] Curtis, F.E., Mitchell, T. and Overton, M.L., 2017. A BFGS-SQP method
    for nonsmooth, nonconvex, constrained optimization and its evaluation
    using relative minimization profiles. Optimization Methods and Software,
    32(1), pp.148-181. https://doi.org/10.1080/10556788.2016.1208749

    [2] Lewis, A.S. and Overton, M.L., 2013. Nonsmooth optimization via
    quasi-Newton methods. Mathematical Programming, 141(1), pp.135-163.
"""

from typing import Callable

import numpy as np
import numpy.typing as npt
from numpy.linalg import norm
from scipy.optimize import Bounds, OptimizeResult, lsq_linear, minimize

from ._inverse_hessian import make_inverse_hessian
from .bfgs import (
    _LS_NO_DECREASE,
    _make_callback,
    _min_norm_in_hull,
    _update_gradient_set,
    _weak_wolfe_line_search,
)


def _violation(ci: npt.NDArray, ce: npt.NDArray) -> float:
    """ l1 violation v = sum(max(ci, 0)) + sum(|ce|) """
    return np.sum(np.maximum(ci, 0.0)) + np.sum(np.abs(ce))


def _violation_grad(ci, Ji, ce, Je) -> npt.NDArray:
    """ Gradient of v (Jacobians are (m, n)); a subgradient at the kinks """
    return Ji.T @ (ci > 0).astype(float) + Je.T @ np.sign(ce)


def _parse_constraints(constraints, bounds, n: int, args: tuple) -> Callable:
    """ Returns ``cfun(x) -> (ci, Ji, ce, Je)`` in GRANSO's convention

    ``constraints`` are scipy dicts ``{'type': 'ineq' | 'eq', 'fun', 'jac',
    'args'}`` with scipy's sign convention ``fun(x) >= 0`` for inequalities;
    they are flipped to ``ci(x) = -fun(x) <= 0``. ``bounds`` (a sequence of
    ``(lb, ub)`` pairs or ``scipy.optimize.Bounds``) become inequalities too.
    """
    if isinstance(constraints, dict):
        constraints = (constraints,)
    ineq, eq = [], []
    for con in constraints or ():
        if not isinstance(con, dict):
            raise TypeError("constraints must be dicts {'type', 'fun', 'jac'}")
        if "jac" not in con or not callable(con["jac"]):
            raise ValueError("every constraint needs a callable 'jac'")
        kind = con["type"]
        if kind not in ("ineq", "eq"):
            raise ValueError(f"unknown constraint type {kind!r}")
        (ineq if kind == "ineq" else eq).append(con)

    lb = np.full(n, -np.inf)
    ub = np.full(n, np.inf)
    if bounds is not None:
        if isinstance(bounds, Bounds):
            lb = np.broadcast_to(np.asarray(bounds.lb, dtype=float), (n,))
            ub = np.broadcast_to(np.asarray(bounds.ub, dtype=float), (n,))
        else:
            if len(bounds) != n:
                raise ValueError("bounds must have one (lb, ub) pair per variable")
            lb = np.array([-np.inf if b[0] is None else b[0] for b in bounds], dtype=float)
            ub = np.array([np.inf if b[1] is None else b[1] for b in bounds], dtype=float)
    ilb, iub = np.flatnonzero(np.isfinite(lb)), np.flatnonzero(np.isfinite(ub))
    I = np.eye(n)

    def stack(cons, x, sign):
        vals = [np.atleast_1d(np.asarray(c["fun"](x, *c.get("args", args)), dtype=float))
                for c in cons]
        jacs = [np.atleast_2d(np.asarray(c["jac"](x, *c.get("args", args)), dtype=float))
                for c in cons]
        return (sign * np.concatenate(vals) if vals else np.zeros(0),
                sign * np.vstack(jacs) if jacs else np.zeros((0, n)))

    def cfun(x):
        ci, Ji = stack(ineq, x, -1.0)
        ce, Je = stack(eq, x, 1.0)
        # bounds: lb - x <= 0, x - ub <= 0
        ci = np.concatenate((ci, lb[ilb] - x[ilb], x[iub] - ub[iub]))
        Ji = np.vstack((Ji, -I[ilb], I[iub]))
        return ci, Ji, ce, Je

    return cfun


def _steering_dual_qp(M: npt.NDArray, q: npt.NDArray, lb: npt.NDArray,
                      ub: npt.NDArray) -> npt.NDArray:
    """ min 0.5 y^T M y + q^T y  s.t.  lb <= y <= ub (scipy L-BFGS-B)

    M and q become tiny near a solution, so the QP is normalised first;
    otherwise the absolute gradient tolerance of L-BFGS-B stops it too early
    and the steered direction is not accurate enough to converge.
    """
    scale = max(np.max(np.abs(M)), np.max(np.abs(q)), np.finfo(float).tiny)
    M, q = M / scale, q / scale
    y0 = np.clip(np.zeros_like(q), lb, ub)
    sol = minimize(lambda y: (0.5 * y @ M @ y + q @ y, M @ y + q), y0, jac=True,
                   method="L-BFGS-B", bounds=list(zip(lb, ub)),
                   options={"ftol": 0.0, "gtol": 1e-14, "maxiter": 500})
    return np.clip(sol.x, lb, ub)


def _local_stationarity(mu: float, gf, ci, Ji, ce, Je, evaldist: float) -> float:
    """ Smallest norm in the subdifferential of phi at x, near-active constraints relaxed

    A constraint is near-active when its linearisation vanishes within
    ``evaldist`` of x (``|c_j| <= evaldist * ||grad c_j||``); its multiplier
    may then take any value in [0, 1] (inequality) or [-1, 1] (equality),
    as at a kink of phi. The other constraints contribute their fixed
    gradient. For smooth f and constraints this is a KKT test with
    multipliers scaled by mu; for nonsmooth f the gradient-set test applies.
    """
    ni = np.abs(ci) <= evaldist * norm(Ji, axis=1)
    ne = np.abs(ce) <= evaldist * norm(Je, axis=1)
    g = mu * gf + Ji[~ni].T @ (ci[~ni] > 0).astype(float) + Je[~ne].T @ np.sign(ce[~ne])
    A = np.vstack((Ji[ni], Je[ne])).T
    if A.shape[1] == 0:
        return norm(g)
    lb = np.concatenate((np.zeros(ni.sum()), -np.ones(ne.sum())))
    t = lsq_linear(A, -g, bounds=(lb, np.ones(len(lb)))).x
    return norm(g + A @ t)


def _steering(H, mu: float, gf, ci, Ji, ce, Je, c_viol: float, c_mu: float,
              maxit: int):
    """ Steered search direction (Curtis, Mitchell and Overton 2017, Procedure 1)

    The QP

        min_d  mu gf^T d + sum max(ci + Ji d, 0) + sum |ce + Je d| + 0.5 d^T H^-1 d

    (their eq. 7, plus equality constraints) is solved through its dual (their
    eqs. 8 and 9): with ``C = [Je; Ji]^T`` and ``c = [ce; ci]``,

        min_y 0.5 y^T (C^T H C) y + (C^T H mu gf - c)^T y,
        -1 <= y_e <= 1, 0 <= y_i <= 1,     d = -H (mu gf + C y).

    The direction is accepted when its predicted violation reduction
    ``l(d) = v - v_lin(d)`` is at least ``c_viol`` times that of the pure
    feasibility direction (``mu = 0``); otherwise ``mu`` is multiplied by
    ``c_mu``, at most ``maxit`` times.

    Returns ``(d, mu)``.
    """
    c = np.concatenate((ce, ci))
    C = np.vstack((Je, Ji)).T
    lb = np.concatenate((-np.ones(len(ce)), np.zeros(len(ci))))
    ub = np.ones(len(c))
    HC = H.apply(C)
    M = C.T @ HC
    M = 0.5 * (M + M.T)
    Hgf = H.apply(gf)
    v = _violation(ci, ce)
    # slack for the inexact QP solution, same value as in GRANSO
    tol = np.sqrt(np.finfo(float).eps) * max(v, 1.0)

    def direction(mu):
        y = _steering_dual_qp(M, C.T @ (mu * Hgf) - c, lb, ub)
        return -mu * Hgf - HC @ y

    def reduction(d):
        return v - _violation(ci + Ji @ d, ce + Je @ d)

    d = direction(mu)
    l_d = reduction(d)
    if l_d >= c_viol * v - tol:
        return d, mu
    l_ref = reduction(direction(0.0))
    if l_ref <= tol: # no feasibility progress is predicted anyway
        return d, mu
    for _ in range(maxit):
        if l_d >= c_viol * l_ref - tol:
            break
        mu *= c_mu
        d = direction(mu)
        l_d = reduction(d)
    return d, mu


STATUS_MESSAGES = {
    0: "Converged: feasible and norm of the penalty gradient below opt_tol",
    1: "Maximum number of iterations exceeded",
    2: "Converged: feasible and stationary within opt_tol (smallest vector in "
       "the convex hull of recent penalty gradients, or in the subdifferential "
       "of the penalty with near-active constraints)",
    3: "Step size below xtol",
    5: "Line search failed: no decrease found along the steepest-descent direction",
    99: "`callback` raised `StopIteration`",
}


def granso(fun, x0, args=(), jac=None, callback=None, maxiter=None, tol=None,
           disp=False, bounds=None, constraints=(), **options):
    r""" Lean BFGS-SQP for nonsmooth constrained optimization (after GRANSO)

    Minimises ``fun`` subject to ``constraints`` and ``bounds`` with the
    BFGS-SQP method of Curtis, Mitchell and Overton (2017). This is a
    simplified version, not the authors' GRANSO package; the module docstring
    lists the differences. Can be called directly or passed as ``method`` to
    ``scipy.optimize.minimize``.

    Args:
        fun (callable): objective; with ``jac=True`` it returns ``(f, g)``
        x0 (array): initial point (need not be feasible)
        args (tuple): extra arguments for ``fun``, ``jac`` and constraints
            without their own ``'args'``
        jac (bool | callable): ``True`` or a function returning the gradient
        callback (callable): as in :func:`~tdcpy.optimize.bfgs.bfgs_weak_wolfe`;
            ``intermediate_result`` also carries ``maxcv`` and ``mu``
        maxiter (int): maximum number of iterations, default 1000
        tol (float): same as option ``opt_tol``
        disp (bool): print one line per iteration
        bounds: sequence of ``(lb, ub)`` pairs (``None`` for no bound) or
            ``scipy.optimize.Bounds``
        constraints: scipy-style dicts ``{'type': 'ineq' | 'eq', 'fun': ...,
            'jac': ...}``, with ``fun(x) >= 0`` for inequalities and
            ``fun(x) = 0`` for equalities; ``jac`` returns the ``(m, n)``
            Jacobian (or an ``(n,)`` gradient) and is required

    Options:
        opt_tol (float): tolerance of the stationarity tests, default 1e-6
            (GRANSO uses 1e-8, which f's rounding often makes unreachable
            when |f| is of order one)
        viol_ineq_tol, viol_eq_tol (float): a point is feasible when every
            inequality is violated by at most ``viol_ineq_tol`` and every
            equality by at most ``viol_eq_tol``; defaults 0 and 1e-6
        mu0 (float): initial penalty parameter, default 1
        steering_c_viol (float): required fraction of the predicted violation
            reduction, default 0.1
        steering_c_mu (float): factor that lowers ``mu``, default 0.9
        steering_maxit (int): reductions of ``mu`` per iteration, default 10
        evaldist, ngrad, xtol, c1, c2, alpha0, ls_maxiter, memory: as in
            :func:`~tdcpy.optimize.bfgs.bfgs_weak_wolfe` (defaults 1e-4,
            ``min(100, 2 n, n + 10)``, 1e-12, 1e-4, 0.1, 1, 40, None)

    Returns:
        OptimizeResult with ``x``, ``fun`` and ``jac`` (of the objective, not
        the penalty), ``maxcv`` (largest constraint violation), ``mu`` (final
        penalty parameter), ``hess_inv``, ``nit``, ``nfev``, ``njev``,
        ``status``, ``message`` (see ``STATUS_MESSAGES``), ``success`` (True
        for status 0 and 2) and ``stationarity``.

    Note:
        The stationarity tests use the penalty function at the current
        ``mu``: the Lewis-Overton gradient set (restarted whenever ``mu``
        changes) and the subdifferential of ``phi`` at ``x`` with the
        constraints within ``evaldist`` relaxed. A run stops only at a
        feasible point; an infeasible stationary point of ``phi`` ends with a
        failed line search or ``maxiter``.
    """
    options.pop("hess", None)
    options.pop("hessp", None)

    x = np.asarray(x0, dtype=float).flatten()
    n = len(x)

    if maxiter is None:
        maxiter = 1000
    opt_tol = tol if tol is not None else options.get("opt_tol", 1e-6)
    viol_ineq_tol = options.get("viol_ineq_tol", 0.0)
    viol_eq_tol = options.get("viol_eq_tol", 1e-6)
    mu = options.get("mu0", 1.0)
    c_viol = options.get("steering_c_viol", 0.1)
    c_mu = options.get("steering_c_mu", 0.9)
    steering_maxit = options.get("steering_maxit", 10)
    evaldist = options.get("evaldist", 1e-4)
    ngrad = options.get("ngrad", min(100, 2 * n, n + 10))
    xtol = options.get("xtol", 1e-12)
    c1 = options.get("c1", 1e-4)
    c2 = options.get("c2", 0.1)
    alpha0 = options.get("alpha0", 1.0)
    ls_maxiter = options.get("ls_maxiter", 40)
    memory = options.get("memory", None)

    if jac is True:
        def fobj(z):
            return fun(z, *args)
    elif callable(jac):
        def fobj(z):
            return fun(z, *args), jac(z, *args)
    else:
        raise ValueError("This solver requires jac=True or jac=callable")
    cfun = _parse_constraints(constraints, bounds, n, args)

    nfev = 0

    def evaluate(z):
        """ Everything at z: (f, gf, ci, Ji, ce, Je) """
        nonlocal nfev
        nfev += 1
        f, gf = fobj(z)
        return (f, np.asarray(gf, dtype=float), *cfun(z))

    def penalty(ev, mu):
        f, gf, ci, Ji, ce, Je = ev
        return mu * f + _violation(ci, ce), mu * gf + _violation_grad(ci, Ji, ce, Je)

    def maxcv(ev):
        ci, ce = ev[2], ev[4]
        return max(np.max(ci, initial=0.0), np.max(np.abs(ce), initial=0.0))

    def is_feasible(ev):
        ci, ce = ev[2], ev[4]
        return (np.all(ci <= viol_ineq_tol)
                and np.all(np.abs(ce) <= viol_eq_tol))

    ev = evaluate(x)
    phi, gphi = penalty(ev, mu)
    if not (np.isfinite(phi) and np.all(np.isfinite(gphi))):
        raise ValueError("f, the constraints or their gradients are not finite at x0")

    cb = _make_callback(callback)
    H = make_inverse_hessian(n, memory)
    G = [gphi.copy()] # penalty gradients of the stationarity test

    def stationarity():
        hull = _min_norm_in_hull(np.column_stack(G)) if len(G) > 1 else norm(gphi)
        return min(hull, _local_stationarity(mu, ev[1], *ev[2:], evaldist))

    k = 0
    status = None
    small_step = False
    while True:
        # stop only at feasible points; at infeasible ones steering continues
        if is_feasible(ev):
            if norm(gphi) <= opt_tol:
                status = 0
                break
            if stationarity() <= opt_tol:
                status = 2
                break
        if small_step: # checked after the stationarity tests of the last point
            status = 3
            break
        if k >= maxiter:
            status = 1
            break

        # search direction: plain BFGS when feasible, steered otherwise
        if _violation(ev[2], ev[4]) > 0:
            p, mu_new = _steering(H, mu, ev[1], *ev[2:], c_viol, c_mu, steering_maxit)
            if mu_new != mu:
                mu = mu_new
                phi, gphi = penalty(ev, mu)
                G = [gphi.copy()]
        else:
            p = -H.apply(gphi)
        if not np.dot(gphi, p) < 0: # not a descent direction of phi
            H.reset()
            p = -gphi

        # line search on phi(.; mu), remembering the full evaluations
        evals = {}

        def fg(z):
            e = evaluate(z)
            evals[z.tobytes()] = e
            return penalty(e, mu)

        alpha_init = alpha0 / max(1.0, norm(p)) if H.is_identity else alpha0
        alpha, x_new, phi_new, gphi_new, _, ls_status = _weak_wolfe_line_search(
            fg, x, p, phi, gphi, c1=c1, c2=c2, alpha0=alpha_init, max_iter=ls_maxiter,
        )
        if ls_status == _LS_NO_DECREASE:
            if H.is_identity:
                status = 5
                break
            H.reset()
            continue

        s = x_new - x
        H.update(s, gphi_new - gphi)
        x, phi, gphi, ev = x_new, phi_new, gphi_new, evals[x_new.tobytes()]
        k += 1
        G = _update_gradient_set(G, gphi, norm(s), evaldist, ngrad)

        if disp:
            print(f"iter {k:4d} | f = {ev[0]:.6e} | maxcv = {maxcv(ev):.2e} | "
                  f"mu = {mu:.2e} | alpha = {alpha:.2e} | ls = {ls_status}")
        if cb is not None:
            try:
                cb(OptimizeResult(x=x.copy(), fun=ev[0], maxcv=maxcv(ev), mu=mu, nit=k))
            except StopIteration:
                status = 99
                break
        small_step = norm(s) <= xtol * max(1.0, norm(x))

    result = OptimizeResult(
        x=x,
        fun=ev[0],
        jac=ev[1],
        maxcv=maxcv(ev),
        mu=mu,
        hess_inv=H.to_result(),
        nfev=nfev,
        njev=nfev,
        nit=k,
        status=status,
        success=status in (0, 2),
        message=STATUS_MESSAGES[status],
        stationarity=stationarity(),
    )
    if disp:
        print(result.message)
    return result
