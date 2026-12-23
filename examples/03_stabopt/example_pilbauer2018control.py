# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Adam Peichl

r"""
Example - fixed-order controller with an inverse shaper
========================================================

We consider the set-up of :cite:`pilbauer2018control`, Section 5: two carts
coupled by a spring, with a pendulum attached to the second cart. The force
:math:`F` acts on the first cart and the output is the position :math:`x_2` of
the second cart. The pendulum mode :math:`\pm j\omega`,
:math:`\omega = 3.826` rad/s, is compensated by an inverse DZV shaper
:math:`S` in the feedback path of :math:`x_2`,

.. math::

    v(t) = S^{-1} x_2, \qquad
    S(s) = a + (1 - a)\, \frac{e^{-s\tau} - e^{-s(\tau + T)}}{sT},

with :math:`a = 0.4738`, :math:`\tau = 0.6158` and :math:`T = 0.4105`. A
sixth-order controller acts on :math:`x_2` and on the integrated tracking
error :math:`q`,

.. math::

    \dot{q} = v - r, \qquad u = -C_y(s)\, x_2 - C_v(s)\, q, \qquad
    [C_y, C_v] = \frac{[n_y(s), n_v(s)]}{d_K(s)},

with a monic denominator :math:`d_K` of degree 6, i.e. 20 coefficients
:math:`p`. The closed loop is a delay differential-algebraic equation (DDAE)
with the delays :math:`\{0, \tau, \tau + T\}`, eqs. (27)-(30) of
:cite:`pilbauer2018control`.

The pendulum mode is a zero of both the plant and the shaper, so it is a
closed-loop root for every controller, and so is :math:`s = 0`. As in
:cite:`pilbauer2018control`, both are left out of the spectral abscissa
(the *modified* spectral abscissa :math:`\alpha(p)`), which we minimize with
`tdcpy.optimize.bfgs.bfgs_weak_wolfe` (:cite:`lewis2013nonsmooth`).

We shall follow these steps:

1. define the plant and the shaper
2. build the closed-loop DDAE from the controller coefficients
3. compute the modified spectral abscissa and its gradient
4. evaluate the controller of :cite:`pilbauer2018control`
5. re-optimize it with nonsmooth BFGS

"""

import matplotlib.pyplot as plt
import numpy as np
from scipy import linalg

import tdcpy.plot
from tdcpy.optimize.bfgs import bfgs_weak_wolfe
from tdcpy.stability.characteristic_roots import roots_ddae

# %%
# **Step 1:** Plant and shaper
#
# State :math:`x = [x_1, \dot{x}_1, x_2, \dot{x}_2, \theta, \dot{\theta}]`,
# eqs. (21)-(22) of :cite:`pilbauer2018control`.

m1, m2, mu1, mu2, k, c = 1.8, 3.25, 14.5, 3.0, 300.0, 1.0
ma, la, g = 2.0, 0.67, 9.81

A = np.zeros((6, 6))
A[0, 1] = A[2, 3] = A[4, 5] = 1.0
A[1] = np.array([-k, -(mu1 + c), k, c, 0, 0]) / m1
A[3] = np.array([k, c, -k, -(mu2 + c), ma * g, 0]) / m2
A[5] = -A[3] / la
A[5, 4] -= g / la
B = np.zeros(6)
B[1] = 1.0 / m1 # F acts on cart 1
C = np.zeros(6)
C[2] = 1.0      # y = x2

# %%
# The DZV shaper is designed for :math:`T = \pi / (2\omega)` (the value 0.474
# printed in :cite:`pilbauer2018control` is a typo; 0.474 is the gain
# :math:`a`), so that :math:`S(\pm j\omega) = 0`.

omega = np.sqrt(g / la)
T = np.pi / (2 * omega)
_m = np.sin(omega * T / 2) / (omega * T / 2)
a = _m / (1 + _m)
tau = (np.pi - omega * T / 2) / omega
hA = np.array([0.0, tau, tau + T])

print(f"omega = {omega:.4f}, a = {a:.4f}, tau = {tau:.4f}, T = {T:.4f}")

# %%
# **Step 2:** Closed-loop DDAE
#
# The controller is realized in observable canonical form. With the state
# :math:`X = [x, q, z, v, x_K]`, where :math:`z` is the state of the shaper and
# :math:`v` the algebraic shaper output, the closed loop reads
#
# .. math::
#
#     E \dot{X}(t) = A_0 X(t) + A_1 X(t - \tau) + A_2 X(t - \tau - T).


def closed_loop(p):
    """E and A[:, :, k] (delays hA) of the closed loop for coefficients p = [d_K[1:], n_y, n_v]"""
    dK, nY, nV = np.r_[1.0, p[:6]], p[6:13], p[13:20]
    Ak = np.zeros((6, 6))
    Ak[:, 0] = -dK[1:]
    Ak[:-1, 1:] = np.eye(5)
    Bk = np.column_stack([nY[1:] - nY[0] * dK[1:], nV[1:] - nV[0] * dK[1:]])

    E = np.eye(15)
    E[8, 8] = 0.0                                 # v is algebraic
    M = np.zeros((15, 15, 3))
    M[:6, :6, 0] = A - nY[0] * np.outer(B, C)     # u = -(xK[0] + nY[0] x2 + nV[0] q)
    M[:6, 6, 0] = -nV[0] * B
    M[:6, 9, 0] = -B
    M[6, 8, 0] = 1.0                              # q' = v - r, r = 0
    M[7, 8, 1] = 1.0 / T                          # z' = (v(t-tau) - v(t-tau-T)) / T
    M[7, 8, 2] = -1.0 / T
    M[8, 8, 0] = -1.0                             # 0 = -v + (x2 - (1-a) z) / a
    M[8, :6, 0] = C / a
    M[8, 7, 0] = -(1 - a) / a
    M[9:, 9:, 0] = Ak                             # xK' = Ak xK + Bk [x2; q]
    M[9:, :6, 0] = np.outer(Bk[:, 0], C)
    M[9:, 6, 0] = Bk[:, 1]
    return E, M


# %%
# **Step 3:** Modified spectral abscissa and its gradient
#
# The roots are computed with `roots_ddae` on horizontal strips (one large
# region is less accurate here) and refined by Newton's method on the
# characteristic matrix :math:`M(s) = sE - \sum_k A_k e^{-s h_k}`. The roots
# at :math:`0` and :math:`\pm j\omega` are left out.

EXCLUDED = np.array([0.0, 1j * omega])


def char_matrix(s, E, M):
    """M(s) and M'(s)"""
    e = np.exp(-s * hA)
    return s * E - M @ e, E + M @ (hA * e)


def null_vectors(s, E, M):
    """left and right null vectors u, v of M(s)"""
    U, _, Vh = linalg.svd(char_matrix(s, E, M)[0])
    return U[:, -1], Vh[-1].conj()


def newton(s, E, M, tol=1e-12, maxit=20):
    for _ in range(maxit):
        Ms, dMs = char_matrix(s, E, M)
        u, v = null_vectors(s, E, M)
        step = (u.conj() @ Ms @ v) / (u.conj() @ dMs @ v)
        s -= step
        if abs(step) < tol * max(1.0, abs(s)):
            return s
    return None


def roots(p, region=(-6.0, 5.0, 0.0, 101.0), height=20.0):
    """closed-loop roots in the upper half of region, without the excluded ones"""
    E, M = closed_loop(p)
    found = []
    for im0 in np.arange(region[2], region[3], height):
        strip = [region[0], region[1], im0 - 1e-3, min(im0 + height, region[3])]
        cr, _ = roots_ddae(E, M, hA, strip)
        for s in (newton(complex(s0), E, M) for s0 in cr):
            if s is None or np.min(np.abs(s - EXCLUDED)) < 1e-6:
                continue
            if all(abs(s - t) > 1e-8 * max(1.0, abs(s)) for t in found):
                found.append(s)
    return np.array(found)


# %%
# The gradient of a simple root :math:`\lambda` with respect to :math:`p_i` is
#
# .. math::
#
#     \frac{\partial \lambda}{\partial p_i} =
#     \frac{u^* \frac{\partial M}{\partial p_i}(\lambda)\, v}{u^* M'(\lambda)\, v},
#     \qquad
#     \frac{\partial M}{\partial p_i}(\lambda) =
#     -\sum_k \frac{\partial A_k}{\partial p_i} e^{-\lambda h_k}.
#
# :math:`A_k` is bilinear in :math:`p`, so central differences of
# `closed_loop` give :math:`\partial A_k / \partial p_i` exactly up to
# rounding. The optimization variable is the relative change
# :math:`x = p / p_0`, which puts all 20 coefficients on the same scale.


def abscissa(x, p0):
    """modified spectral abscissa alpha(p0 * x) and its gradient in x"""
    p = p0 * x
    cl = roots(p)
    s = cl[np.argmax(cl.real)]
    E, M = closed_loop(p)
    u, v = null_vectors(s, E, M)
    den = u.conj() @ char_matrix(s, E, M)[1] @ v
    e = np.exp(-s * hA)
    grad = np.empty(p.size)
    for i in range(p.size):
        h = 1e-6 * max(1.0, abs(p[i]))
        dp = np.zeros(p.size)
        dp[i] = h
        dA = (closed_loop(p + dp)[1] - closed_loop(p - dp)[1]) / (2 * h)
        grad[i] = np.real(u.conj() @ (dA @ e) @ v / den)
    return s.real, grad * p0


# %%
# **Step 4:** The controller of :cite:`pilbauer2018control`
#
# With the coefficients as printed in Box I of :cite:`pilbauer2018control`
# (four significant digits), the modified spectral abscissa is much larger
# than the reported :math:`-2.022`: the rounding moves a low-frequency root.

dK = [54.71, 1395.0, 2.054e4, 1.861e5, 1.065e6, 3.457e6]
nY = [-26.72, -437.5, 5246.0, 1.731e5, 1.789e6, 1.267e7, 2.75e7]
nV = [-78.38, -3125.0, -3.383e4, 3.487e4, 1.433e6, -1.308e6, 2.085e7]
p_box = np.r_[dK, nY, nV]

alpha_box, _ = abscissa(np.ones(20), p_box)
print(f"alpha (Box I as printed) = {alpha_box:.4f}")

# %%
# **Step 5:** Re-optimization with nonsmooth BFGS
#
# We run BFGS from the printed coefficients. To keep this example short, it is
# limited to 30 iterations (about a minute).

sol = bfgs_weak_wolfe(abscissa, np.ones(20), args=(p_box,), jac=True, maxiter=30)

print(sol.message)
print(f"alpha = {alpha_box:.4f} -> {sol.fun:.4f} after {sol.nit} iterations "
      f"({sol.nfev} evaluations)")

# %%
# Longer runs (150 iterations, from the printed coefficients and from five
# random perturbations of them by 2 %) reach :math:`\alpha = -2.377`, close
# to the value reported in :cite:`pilbauer2018control`. These coefficients
# are stored below. At this optimum, several root pairs are rightmost at the
# same time, so :math:`\alpha` is not differentiable there.

dK_opt = [25.33421296189506, 874.2669469538877, 13137.409616918309,
          135035.35813211682, 935458.1150654941, 3648772.484579934]
nY_opt = [22.337769461774947, -2128.680461666252, 6067.2823126107605,
          229455.11937188992, 3125113.349156248, 45215113.24929524,
          116401528.37620057]
nV_opt = [-249.895510227803, 27814.87177251285, -100978.97200055372,
          56698.25943418933, 2226688.474651839, -4169694.5265974426,
          92971971.6796436]
p_opt = np.r_[dK_opt, nY_opt, nV_opt]

cl_opt = roots(p_opt)
alpha_opt = cl_opt.real.max()
active = cl_opt[cl_opt.real > alpha_opt - 1e-4]
print(f"alpha (re-optimized) = {alpha_opt:.4f}")
print("active roots:", np.sort_complex(active))

# %%
# Closed-loop roots for the three controllers. The excluded roots :math:`0`
# and :math:`\pm j\omega` are marked separately.

controllers = [
    ("Box I as printed", p_box, alpha_box),
    (f"BFGS, {sol.nit} iterations", p_box * sol.x, sol.fun),
    ("re-optimized", p_opt, alpha_opt),
]

fig, axes = plt.subplots(1, 3, figsize=(13, 4.5), sharey=True)
for ax, (title, p, alpha) in zip(axes, controllers):
    cl = roots(p, region=(-6.0, 1.0, 0.0, 41.0))
    tdcpy.plot.eigen_plot(np.r_[cl, cl.conj()], ax=ax)
    ax.plot([0, 0, 0], [0, omega, -omega], "ko", mfc="none", label=r"excluded $0, \pm j\omega$")
    ax.axvline(x=alpha, color="red", linestyle="--", label=rf"$\alpha$ = {alpha:.3f}")
    ax.set_title(title)
    ax.set_xlim(-6.0, 1.0)
    ax.set_ylim(-40.0, 40.0)
    ax.legend(loc="lower left")
plt.show()
