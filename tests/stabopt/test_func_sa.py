# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Adam Peichl

import numpy as np
import pytest

from tdcpy.stabopt import gradients
from tdcpy.stabopt.controller_bfgs import design_bfgs
from tdcpy.stabopt.gradients import func_sa

# x'(t) = -4 x(t) - 0.02 x(t-1) + k x(t), stable with abscissa about -2.6
PLANT = (np.eye(1), np.array([[[-4., -0.02]]]), np.array([0., 1.]))
hK = np.array([0.])
ARGS = (*PLANT, hK, np.ones((1, 1, 1)), np.eye(1), np.eye(1))
K = np.array([1.])


@pytest.mark.parametrize("r", [0., -4.])
def test_value_and_gradient(r):
    f, g = func_sa(K, *ARGS, r)
    h = 1e-5
    fd = (func_sa(K + h, *ARGS, -4.)[0] - func_sa(K - h, *ARGS, -4.)[0]) / (2*h)
    assert np.isclose(f, func_sa(K, *ARGS, -4.)[0], atol=1e-6)
    assert np.isclose(g[0], fd, rtol=1e-4)


def test_r_is_forwarded(monkeypatch):
    seen = []
    original = gradients.rightmost_root
    def spy(E, A, hA, r):
        seen.append(r)
        return original(E, A, hA, r=r)
    monkeypatch.setattr(gradients, "rightmost_root", spy)
    func_sa(K, *ARGS)
    func_sa(K, *ARGS, r=-3.)
    assert seen == [0., -3.]
    seen.clear()
    E, P, hP = PLANT
    design_bfgs(E, P, hP, K.reshape(1, 1, 1), hK, np.eye(1), np.eye(1), r=-5.,
                options={"maxiter": 1})
    assert seen and set(seen) == {-5.}
