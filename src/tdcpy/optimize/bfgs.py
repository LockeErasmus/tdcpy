# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Adam Peichl

"""
BFGS with weak Wolfe line search for smooth and nonsmooth problems
------------------------------------------------------------------

Lewis, A.S. and Overton, M.L., 2013. Nonsmooth optimization via quasi-Newton
methods. Mathematical Programming, 141(1), pp.135-163.
"""

import inspect
from typing import Callable

import numpy as np
import numpy.typing as npt
from numpy.linalg import norm
from scipy.optimize import OptimizeResult, minimize

from ._inverse_hessian import make_inverse_hessian


# Line search status codes
_LS_OK = 0              # both weak Wolfe conditions hold
_LS_ARMIJO_ONLY = 1     # sufficient decrease found, curvature condition never met
_LS_NO_DECREASE = 2     # no point with sufficient decrease found, x unchanged


def _weak_wolfe_line_search(fg: Callable, x: npt.NDArray, p: npt.NDArray, f0: float,
                            g0: npt.NDArray, c1: float=1e-4, c2: float=0.1, alpha0: float=1.0,
                            max_iter: int=40, max_expand: int=30):
    """ Bracketing weak Wolfe line search (Lewis and Overton, 2013)

    Looks for ``alpha`` such that ``x + alpha * p`` satisfies

        f(x + alpha p) <= f0 + c1 alpha g0^T p        (Armijo)
        g(x + alpha p)^T p >= c2 g0^T p                (weak curvature)

    Points where ``f`` or ``g`` is not finite are treated as failing the
    Armijo condition (the step is too long).

    Returns:
        tuple ``(alpha, x_new, f_new, g_new, nfev, status)``:

            - status 0: both conditions hold at ``x_new``
            - status 1: the curvature condition was never met; ``x_new`` is the
              longest step found that satisfies the Armijo condition, so
              ``f_new < f0``
            - status 2: no step satisfied the Armijo condition; ``alpha = 0``
              and ``(x_new, f_new, g_new) = (x, f0, g0)``
    """
    g0_dot_p = np.dot(g0, p)
    if not g0_dot_p < 0:
        raise ValueError("Search direction is not a descent direction")

    alpha = alpha0
    alpha_low, alpha_high = 0.0, np.inf
    best = None # longest step satisfying Armijo: (alpha, x, f, g)
    nfev = 0
    n_expand = 0

    for _ in range(max_iter):
        x_new = x + alpha * p
        f_new, g_new = fg(x_new)
        g_new = np.asarray(g_new, dtype=float)
        nfev += 1

        finite = np.isfinite(f_new) and np.all(np.isfinite(g_new))
        if not finite or f_new > f0 + c1 * alpha * g0_dot_p:
            alpha_high = alpha # Armijo failed: step too long
        elif np.dot(g_new, p) < c2 * g0_dot_p:
            alpha_low = alpha  # curvature failed: step too short
            best = (alpha, x_new, f_new, g_new)
        else:
            return alpha, x_new, f_new, g_new, nfev, _LS_OK

        if np.isinf(alpha_high):
            if n_expand >= max_expand:
                break
            n_expand += 1
            alpha *= 2.0
        else:
            alpha = 0.5 * (alpha_low + alpha_high)

    if best is not None:
        return (*best, nfev, _LS_ARMIJO_ONLY)
    return 0.0, x, f0, g0, nfev, _LS_NO_DECREASE


def _min_norm_in_hull(G: npt.NDArray) -> float:
    """ Norm of the smallest vector in the convex hull of the columns of G

    Solves ``min ||G lam||`` subject to ``lam >= 0, sum(lam) = 1``. Any feasible
    ``lam`` gives an upper bound, so an inexact solution only makes the
    stationarity test more conservative.
    """
    k = G.shape[1]
    best = np.min(norm(G, axis=0))
    if k == 1:
        return best
    Q = G.T @ G
    sol = minimize(
        lambda lam: (0.5 * lam @ Q @ lam, Q @ lam),
        np.full(k, 1.0 / k), jac=True, method="SLSQP",
        bounds=[(0.0, 1.0)] * k,
        constraints=({"type": "eq", "fun": lambda lam: np.sum(lam) - 1.0,
                      "jac": lambda lam: np.ones_like(lam)},),
        options={"ftol": 1e-15, "maxiter": 200},
    )
    lam = np.clip(sol.x, 0.0, None)
    if lam.sum() > 0:
        best = min(best, norm(G @ (lam / lam.sum())))
    return best


def _update_gradient_set(G: list, g: npt.NDArray, step_norm: float, evaldist: float,
                         ngrad: int) -> list:
    """ Gradient set G_k of the stopping test (Lewis and Overton 2013, Sec. 6.3)

    After a step longer than ``evaldist`` (tau_x) the set restarts from the new
    gradient. After a short step the new gradient is appended, keeping at most
    ``ngrad`` (J) of the latest gradients. So G_k holds the gradients of the
    current run of short steps.
    """
    if step_norm > evaldist:
        return [g.copy()]
    G = G + [g.copy()]
    return G[-ngrad:]


def _make_callback(callback):
    """ Returns ``cb(res)`` that calls ``callback`` the way scipy does

    Inside ``scipy.optimize.minimize`` the callback is already wrapped (it has
    the attribute ``stop_iteration``) and expects an ``OptimizeResult``. Called
    directly, a callback whose only parameter is ``intermediate_result`` gets
    the ``OptimizeResult``, any other gets a copy of ``x``.
    """
    if callback is None:
        return None
    if hasattr(callback, "stop_iteration"):
        return callback
    try:
        params = set(inspect.signature(callback).parameters)
    except (TypeError, ValueError):
        params = set()
    if params == {"intermediate_result"}:
        return lambda res: callback(intermediate_result=res)
    return lambda res: callback(np.copy(res.x))


# Termination status codes of bfgs_weak_wolfe
STATUS_MESSAGES = {
    0: "Converged: norm of the gradient below gtol",
    1: "Maximum number of iterations exceeded",
    2: "Converged: smallest vector in the convex hull of recent gradients below gtol "
       "(nonsmooth stationarity, Lewis and Overton 2013, Sec. 6.3)",
    3: "Step size below xtol",
    4: "Relative change of f below ftol for `stagnation` consecutive iterations",
    5: "Line search failed: no decrease found along the steepest-descent direction",
    99: "`callback` raised `StopIteration`",
}


def bfgs_weak_wolfe(fun, x0, args=(), jac=None, callback=None,
                    maxiter=None, tol=None, disp=False,
                    return_all=False, bounds=None, constraints=(),
                    **options):
    """ BFGS with weak Wolfe line search for smooth and nonsmooth problems

    Follows Lewis and Overton, "Nonsmooth optimization via quasi-Newton
    methods", Math. Program. 141 (2013): plain BFGS updates with a bracketing
    weak Wolfe line search, and the stopping test of their Sec. 6.3, which
    also works at nonsmooth minima (where the gradient norm does not go to
    zero). The test only decides when to stop; it does not change the
    iterates and costs no extra function evaluations.

    Can be called directly or passed as ``method`` to
    ``scipy.optimize.minimize``.

    Args:
        fun (callable): objective; with ``jac=True`` it returns ``(f, g)``
        x0 (array): initial point
        args (tuple): extra arguments for ``fun`` and ``jac``
        jac (bool | callable): ``True`` or a function returning the gradient
        callback (callable): called after every iteration, either as
            ``callback(x)`` or, if its only parameter is named
            ``intermediate_result``, as ``callback(intermediate_result=res)``
            with ``res.x`` and ``res.fun``. Raise ``StopIteration`` to stop.
        maxiter (int): maximum number of iterations, default 200
        tol (float): same as option ``gtol``
        disp (bool): print one line per iteration
        return_all (bool): store all iterates in ``result.allvecs``

    Options:
        gtol (float): tolerance of both stationarity tests, default 1e-6
        evaldist (float): tau_x of Lewis and Overton (2013, Sec. 6.3): a step
            longer than this restarts the gradient set of the nonsmooth
            stationarity test, default 1e-4
        ngrad (int): J of Sec. 6.3: maximum size of that gradient set
            (``ngrad=1`` reduces the test to ``norm(g) <= gtol``), default
            ``min(100, 2 n, n + 10)``
        xtol (float): stop if ``norm(s) <= xtol * max(1, norm(x))``,
            default 1e-12
        ftol (float): stop if ``|f_prev - f| <= ftol * max(1, |f|)`` holds for
            ``stagnation`` consecutive iterations, default 1e-12
        stagnation (int): see ``ftol``, default 10
        c1, c2 (float): weak Wolfe constants, default 1e-4 and 0.1
        alpha0 (float): initial step length, default 1.0
        ls_maxiter (int): maximum function evaluations per line search,
            default 40
        max_step (float | None): if set, the BFGS direction is scaled to this
            norm when longer, default None (no scaling)
        memory (int | None): None (default) keeps the dense n x n inverse
            Hessian; an integer uses L-BFGS with that many (s, y) pairs. Dense
            is more reliable on nonsmooth problems; use L-BFGS for large n

    Returns:
        OptimizeResult with ``x``, ``fun``, ``jac``, ``hess_inv`` (an array,
        or a ``LinearOperator`` with ``memory``), ``nit``,
        ``nfev``, ``njev`` (every evaluation, including the line search),
        ``status`` and ``message`` (see ``STATUS_MESSAGES``), ``success``
        (True only for status 0 and 2, the two stationarity tests; the step
        and stagnation tests stop the run but do not certify a minimum) and
        ``stationarity`` (norm of the smallest vector in the convex hull of
        the final gradient set of Sec. 6.3; check it when ``success`` is
        False).

    Note:
        ``evaldist`` is an absolute distance, so it assumes ``x`` is scaled
        to order one (e.g. relative scaling ``p = p0 * x``).
    """
    if bounds is not None or (constraints is not None and len(constraints) > 0):
        raise ValueError("bfgs_weak_wolfe does not support bounds or constraints")
    options.pop("hess", None)
    options.pop("hessp", None)

    x = np.asarray(x0, dtype=float).flatten()
    n = len(x)

    if maxiter is None:
        maxiter = 200
    if tol is None:
        tol = options.get("gtol", 1e-6)
    gtol = tol
    evaldist = options.get("evaldist", 1e-4)
    ngrad = options.get("ngrad", min(100, 2 * n, n + 10))
    xtol = options.get("xtol", 1e-12)
    ftol = options.get("ftol", 1e-12)
    stagnation = options.get("stagnation", 10)
    c1 = options.get("c1", 1e-4)
    c2 = options.get("c2", 0.1)
    alpha0 = options.get("alpha0", 1.0)
    ls_maxiter = options.get("ls_maxiter", 40)
    max_step = options.get("max_step", None)
    memory = options.get("memory", None)

    if jac is True: # fun returns (f, g)
        def fg(z):
            return fun(z, *args)
    elif callable(jac):
        def fg(z):
            return fun(z, *args), jac(z, *args)
    else:
        raise ValueError("This solver requires jac=True or jac=callable")

    cb = _make_callback(callback)

    f, g = fg(x)
    g = np.asarray(g, dtype=float)
    nfev = 1
    if not (np.isfinite(f) and np.all(np.isfinite(g))):
        raise ValueError("f or its gradient is not finite at x0")

    H = make_inverse_hessian(n, memory)

    allvecs = [x.copy()] if return_all else None
    G = [g.copy()] # gradient set of the nonsmooth stationarity test

    def stationarity():
        return _min_norm_in_hull(np.column_stack(G))

    k = 0
    n_stagnant = 0
    status = None
    small_step = False

    while True:
        if norm(g) <= gtol:
            status = 0
            break
        if len(G) > 1 and stationarity() <= gtol:
            status = 2
            break
        if small_step:
            status = 3
            break
        if n_stagnant >= stagnation:
            status = 4
            break
        if k >= maxiter:
            status = 1
            break

        p = -H.apply(g)
        if max_step is not None and norm(p) > max_step:
            p *= max_step / norm(p)
        if not np.dot(g, p) < 0: # H lost positive definiteness numerically
            H.reset()
            p = -g

        # steepest-descent step (start or restart): initial step length alpha0
        alpha_init = alpha0 / max(1.0, norm(p)) if H.is_identity else alpha0
        alpha, x_new, f_new, g_new, ls_nfev, ls_status = _weak_wolfe_line_search(
            fg, x, p, f, g, c1=c1, c2=c2, alpha0=alpha_init, max_iter=ls_maxiter,
        )
        nfev += ls_nfev

        if ls_status == _LS_NO_DECREASE:
            if H.is_identity: # already steepest descent: give up
                status = 5
                break
            H.reset() # retry along -g
            continue

        s = x_new - x
        # plain BFGS update, no damping; skipped if s^T y <= 0. Weak Wolfe
        # guarantees s^T y > 0; after an Armijo-only step the pair is still
        # used when s^T y > 0 (as in HANSO)
        H.update(s, g_new - g)

        f_old = f
        x, f, g = x_new, f_new, g_new
        k += 1

        G = _update_gradient_set(G, g, norm(s), evaldist, ngrad)

        if return_all:
            allvecs.append(x.copy())

        if disp:
            print(f"iter {k:3d} | f = {f:.6e} | ||g|| = {norm(g):.3e} | "
                  f"alpha = {alpha:.2e} | ls = {ls_status}")

        if cb is not None:
            try:
                cb(OptimizeResult(x=x.copy(), fun=f, nit=k))
            except StopIteration:
                status = 99
                break

        # step and stagnation tests act at the top of the next iteration,
        # after the stationarity tests of the new point
        small_step = norm(s) <= xtol * max(1.0, norm(x))
        n_stagnant = n_stagnant + 1 if abs(f_old - f) <= ftol * max(1.0, abs(f)) else 0

    result = OptimizeResult(
        x=x,
        fun=f,
        jac=g,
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

    if return_all:
        result.allvecs = allvecs

    return result
