# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Adam Peichl

"""
Inverse Hessian approximations for quasi-Newton methods
-------------------------------------------------------

Two implementations with the same interface:

    - ``DenseInverseHessian``: the full n x n BFGS matrix, O(n^2) per update
    - ``LBFGSInverseHessian``: the last ``memory`` pairs (s, y) and the
      two-loop recursion, O(memory * n) per product

Both are used by ``bfgs_weak_wolfe`` and are meant for GRANSO as well, which
applies the approximation to a matrix of constraint gradients.

For nonsmooth problems full BFGS is the more reliable choice for small and
medium n; L-BFGS is meant for large n (Skajaa 2010, Sec. 5.5; Asl and Overton
2020).
"""

from collections import deque

import numpy as np
import numpy.typing as npt
from scipy.sparse.linalg import LinearOperator


class _InverseHessian:
    """ Common interface of the inverse Hessian approximations

    Attributes:
        n (int): dimension
        is_identity (bool): True until the first accepted update, and again
            after ``reset()``
    """

    n: int
    is_identity: bool

    def apply(self, V: npt.ArrayLike) -> npt.NDArray:
        """ Product ``H @ V`` for a vector (n,) or a matrix (n, k) """
        raise NotImplementedError

    def update(self, s: npt.ArrayLike, y: npt.ArrayLike) -> bool:
        """ BFGS update with the pair (s, y)

        The update is skipped if ``s^T y <= 0`` (it would destroy positive
        definiteness). Returns True if the update was applied.
        """
        raise NotImplementedError

    def reset(self) -> None:
        """ Back to the identity """
        raise NotImplementedError

    def to_result(self):
        """ Value for ``OptimizeResult.hess_inv`` """
        raise NotImplementedError

    def todense(self) -> npt.NDArray:
        """ The approximation as an n x n array """
        return self.apply(np.eye(self.n))

    @staticmethod
    def _pair(s, y):
        s = np.asarray(s, dtype=float).reshape(-1)
        y = np.asarray(y, dtype=float).reshape(-1)
        return s, y, float(s @ y)


class DenseInverseHessian(_InverseHessian):
    """ Full BFGS inverse Hessian approximation

    Starts from the identity. Before the first update it is rescaled to
    ``(s^T y / y^T y) I`` (Nocedal and Wright, eq. 6.20).
    """

    def __init__(self, n: int):
        self.n = n
        self.reset()

    def reset(self) -> None:
        self.H = np.eye(self.n)
        self.is_identity = True

    def apply(self, V):
        return self.H @ np.asarray(V, dtype=float)

    def update(self, s, y) -> bool:
        s, y, sy = self._pair(s, y)
        if not sy > 0:
            return False
        if self.is_identity:
            self.H = (sy / (y @ y)) * np.eye(self.n)
        rho = 1.0 / sy
        V = np.eye(self.n) - rho * np.outer(s, y)
        self.H = V @ self.H @ V.T + rho * np.outer(s, s)
        self.is_identity = False
        return True

    def to_result(self):
        return self.H.copy()

    def todense(self):
        return self.H.copy()


class LBFGSInverseHessian(_InverseHessian):
    """ Limited memory BFGS inverse Hessian approximation

    Keeps the last ``memory`` pairs (s, y). The initial matrix is
    ``gamma I`` with ``gamma = s^T y / y^T y`` of the latest pair (standard
    L-BFGS scaling, Nocedal and Wright, eq. 7.20), and the product is computed
    by the two-loop recursion (Nocedal and Wright, Algorithm 7.4).
    """

    def __init__(self, n: int, memory: int):
        if int(memory) != memory or memory < 1:
            raise ValueError(f"memory has to be a positive integer, got {memory!r}")
        self.n = n
        self.memory = int(memory)
        self.reset()

    def reset(self) -> None:
        self.pairs = deque(maxlen=self.memory) # (s, y, rho), oldest first
        self.gamma = 1.0
        self.is_identity = True

    def apply(self, V):
        V = np.asarray(V, dtype=float)
        if V.ndim not in (1, 2):
            raise ValueError("Input must be a vector or a 2d matrix")
        Q = V.reshape(self.n, -1).copy() # columns are handled together
        alphas = []
        for s, y, rho in reversed(self.pairs): # newest to oldest
            a = rho * (s @ Q)
            Q -= np.outer(y, a)
            alphas.append(a)
        R = self.gamma * Q
        for (s, y, rho), a in zip(self.pairs, reversed(alphas)): # oldest to newest
            b = rho * (y @ R)
            R += np.outer(s, a - b)
        return R.reshape(V.shape)

    def update(self, s, y) -> bool:
        s, y, sy = self._pair(s, y)
        if not sy > 0:
            return False
        self.pairs.append((s, y, 1.0 / sy)) # deque drops the oldest pair
        self.gamma = sy / (y @ y)
        self.is_identity = False
        return True

    def copy(self) -> "LBFGSInverseHessian":
        other = LBFGSInverseHessian(self.n, self.memory)
        other.pairs.extend(self.pairs)
        other.gamma = self.gamma
        other.is_identity = self.is_identity
        return other

    def to_result(self):
        # snapshot, so later updates do not change the returned operator
        snapshot = self.copy()
        return LinearOperator((self.n, self.n), matvec=snapshot.apply,
                              matmat=snapshot.apply, rmatvec=snapshot.apply,
                              dtype=float)


def make_inverse_hessian(n: int, memory: int | None=None) -> _InverseHessian:
    """ Dense approximation for ``memory=None``, L-BFGS with ``memory`` pairs otherwise """
    if memory is None:
        return DenseInverseHessian(n)
    return LBFGSInverseHessian(n, memory)
