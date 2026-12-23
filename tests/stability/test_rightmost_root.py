# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Adam Peichl
# Copyright (C) 2026 Adrian Saldanha

"""
Docstring for test.stability.test_gamma_r
"""

import logging
import pytest

import tests.examples

import numpy as np
from tdcpy.stability import characteristic_roots
from tdcpy.stability.characteristic_roots import rightmost_root, roots_ddae

def problem_20260220():
    """ Problem specifically connected to RMR obtained in BFGS optimization """
    E = np.array([
        [1, 0, 0, 0, 0, 0, 0],
        [0, 1, 0, 0, 0, 0, 0],
        [0, 0, 1, 0, 0, 0, 0],
        [0, 0, 0, 0, 0, 0, 0],
        [0, 0, 0, 0, 0, 0, 0],
        [0, 0, 0, 0, 0, 0, 0],
        [0, 0, 0, 0, 0, 0, 0]
    ])

    A0 = np.array([
        [-0.08, -0.03, 0.2, 0, 0, 0, 0],
        [0.2, -0.04, -0.005, 0, 0, 0, 0],
        [-0.06, 0.2, -0.07, 0, 0, 0, 0],
        [1, 0, 0, 0, 0, 0, -1],
        [0, 1, 0, 0, 0, -1, 0],
        [0, 0, 1, 0, -1, 0, 0],
        [0, 0, 0, -1, 0, 0, 0]
    ])

    A1 = np.array([
        [0, 0, 0, 0, 0, 0, 0],
        [0, 0, 0, 0, 0, 0, 0],
        [0, 0, 0, 0, 0, 0, 0],
        [0, 0, 0, 3, 0, 0, 0],
        [0, 0, 0, 4, 0, 0, 0],
        [0, 0, 0, 1, 0, 0, 0],
        [0, 0, 0, 0, 0, 0, 0]
    ])

    A2 = np.array([
        [0, 0, 0, -0.1, 0, 0, 0],
        [0, 0, 0, -0.2, 0, 0, 0],
        [0, 0, 0, 0.1, 0, 0, 0],
        [0, 0, 0, 0.4, 0, 0, 0],
        [0, 0, 0, -0.4, 0, 0, 0],
        [0, 0, 0, -0.4, 0, 0, 0],
        [0, 0, 0, 0, 0, 0, 0]
    ])

    A3 = np.array([
        [0, 0, 0, 0, 0, 0, 0],
        [0, 0, 0, 0, 0, 0, 0],
        [0, 0, 0, 0, 0, 0, 0],
        [0, 0, 0, 0, 0, 0, 0],
        [0, 0, 0, 0, 0, 0, 0],
        [0, 0, 0, 0, 0, 0, 0],
        [0, 0, 0, 0, 1.146471826538495, -0.485057279586679, 0.235365617136169]
    ])

    hA = np.array([0, 2.5, 5, 0])

    return E, np.stack([A0, A1, A2, A3], axis=2), hA
    

CASES = [
    pytest.param(
        (np.eye(4), ) + tests.examples.tds_control_manual_example_2_1(),
        0,
        {},
        {"rmr": 0.6176424667764324 + 0j},
        id="tds_control_manual_example_2_1_r=0",
    ),
    pytest.param(
        (np.eye(4), ) + tests.examples.tds_control_manual_example_2_1(),
        -1,
        {},
        {"rmr": 0.6176424667764324 + 0j},
        id="tds_control_manual_example_2_1_r=-1",
    ),
    pytest.param(
        (np.eye(4), ) + tests.examples.tds_control_manual_example_2_1(),
        -10,
        {},
        {"rmr": 0.6176424667764324 + 0j},
        id="tds_control_manual_example_2_1_r=-10",
    ),
    pytest.param(
        problem_20260220(),
        0,
        {},
        {"rmr": -0.001118911788916191-0.0011739231139356607j},
        id="problem-20260220_r=0",
    ),
    pytest.param(
        problem_20260220(),
        -1,
        {},
        {"rmr": -0.001118911788916191-0.0011739231139356607j},
        id="problem-20260220_r=-1",
    ),
]

@pytest.mark.parametrize(
    argnames="factory, r, func_kwargs, expected_results",
    argvalues=CASES,
)
def test_rightmost_root(factory, r, func_kwargs, expected_results, enable_plot: bool) -> None:
    """ Tests rightmost_root  """

    E, A, hA = factory

    rmr, meta = rightmost_root(E, A, hA, r=r, **func_kwargs)

    expected_rmr = expected_results.get("rmr", None)
    if expected_rmr:
        # note: we care only about real part as it is right-most root
        assert np.isclose(np.real(rmr), np.real(expected_rmr), rtol=1e-6, atol=1e-6)

    print(rmr, expected_rmr, rmr-expected_rmr)

    if enable_plot:
        raise NotImplementedError("Plotting not implemented yet for gamma_r tests.")


def _delay_free_and_delayed(a, b, tau=1.):
    """ x'(t) = a x(t) + b x(t - tau), a and b are vectors of decoupled states """
    return np.eye(len(a)), np.stack([np.diag(a), np.diag(b)], axis=2), np.array([0., tau])


@pytest.mark.parametrize("r", [-1., [-1., 1., 0., 5.]], ids=["half-plane", "rectangle"])
@pytest.mark.parametrize("extra", [0., -1e-3], ids=["1 delay", "2 delays"])
def test_roots_zero_matrix_at_zero_delay(r, extra):
    """ x'(t) = -x(t-1) + extra x(t-2): zero matrix at delay 0 must not matter """
    E = np.eye(1)
    A = np.array([[[0., -1., extra]]])
    hA = np.array([0., 1., 2.])
    for A_, hA_ in ((A, hA), (A[:, :, 1:], hA[1:])): # with and without the h=0 term
        roots, _ = roots_ddae(E, A_, hA_, r)
        s = roots[np.argmax(roots.imag)]
        assert abs(s + np.exp(-s) - extra * np.exp(-2*s)) < 1e-9
        assert np.isclose(s, -0.31813 + 1.33724j, atol=5e-3)


def test_roots_all_matrices_zero():
    """ x'(t) = 0 has a single root at the origin """
    roots, _ = roots_ddae(np.eye(1), np.zeros((1, 1, 2)), np.array([0., 1.]), -1.)
    assert np.allclose(roots, [0.])


def test_rightmost_root_left_of_r():
    """ No root right of r: the fallback has to return the verified root

    The second matrix (1 - 2e, 2) makes E s + sum(A exp(-s h)) singular at
    s = -1, which is the eigenvalue of the first state.
    """
    E, A, hA = _delay_free_and_delayed([-1., 1. - 2*np.e], [0., 2.])
    reference, _ = rightmost_root(E, A, hA, r=-3.)
    rmr, info = rightmost_root(E, A, hA, r=0.)
    assert info.found
    assert np.isclose(rmr, reference, atol=1e-6)
    assert np.linalg.svd(info.M, compute_uv=False)[-1] < 1e-6


def test_rightmost_root_roughly_approximated():
    """ The best eigenvalue at r=0 has residual 4.5e-6 > residual_max

    It must be corrected, not rejected in favour of the root at about -2.37.
    """
    A = np.array([[[-5.667, -0.778, -0.463], [0.056, -0.340, -0.296]],
                  [[1.397, -0.347, 0.211], [-6.379, 0.364, 0.135]]])
    hA = np.array([0., 0.922, 0.5])
    reference, _ = rightmost_root(np.eye(2), A, hA, r=-3.)
    rmr, info = rightmost_root(np.eye(2), A, hA, r=0.)
    assert info.found
    assert np.isclose(reference.real, -1.6926, atol=5e-3)
    assert np.isclose(rmr.real, reference.real, atol=1e-8)


@pytest.mark.parametrize("estimate", [True, False], ids=["estimate", "spurious only"])
def test_rightmost_root_missed_by_roots_ddae(monkeypatch, estimate):
    """ Discretization has eigenvalues well to the right of the found roots

    The missed rightmost root has to be recovered, either from its own estimate
    or because Newton corrections of the spurious eigenvalue 5 lead to it.
    """
    E, A, hA = _delay_free_and_delayed([1. - 2*np.e], [2.])
    roots, info = roots_ddae(E, A, hA, -4.)
    reference = roots[np.argmax(roots.real)]
    rest = roots[roots.real < reference.real - 0.1]
    assert rest.size > 0

    eigenvalues = np.r_[info.discretization_eigenvalues if estimate else rest, 5. + 0j]
    info = info._replace(discretization_eigenvalues=eigenvalues)
    monkeypatch.setattr(characteristic_roots, "roots_ddae", lambda *a, **k: (rest, info))

    rmr, rmr_info = rightmost_root(E, A, hA, r=-4.)
    assert rmr_info.found
    assert np.isclose(rmr, reference, atol=1e-8)
