#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Unit testing for electronic propagation and basis transformations"""

import numpy as np
import pytest

import mudslide
from mudslide.models.electronics import transform_gradient
from mudslide.propagation import propagate_interpolated_rk4, rk4


def symmetric(rng, *shape):
    """random matrices that are symmetric in the last two indices"""
    out = rng.normal(size=shape)
    return 0.5 * (out + np.swapaxes(out, -1, -2))


def random_step(nstates, ndof, seed=0):
    """Hamiltonians, couplings, and velocities at the start and the end of a time step"""
    rng = np.random.default_rng(seed)

    def coupling():
        out = rng.normal(size=(nstates, nstates, ndof))
        return out - out.transpose(1, 0, 2)

    h0 = np.diag(np.linspace(0.0, 0.2, nstates)) + 0.01 * symmetric(rng, nstates, nstates)
    h1 = h0 + 0.01 * symmetric(rng, nstates, nstates)
    tau0, tau1 = coupling(), coupling()
    vel0, vel1 = 0.01 * rng.normal(size=ndof), 0.01 * rng.normal(size=ndof)

    psi = rng.normal(size=nstates) + 1j * rng.normal(size=nstates)
    psi /= np.linalg.norm(psi)
    return np.outer(psi, psi.conj()), h0, tau0, vel0, h1, tau1, vel1


@pytest.mark.parametrize("nstates, ndof", [(2, 1), (3, 6), (5, 4)])
def test_interpolated_rk4(nstates, ndof):
    """Compare to integrating the original equations, without the interaction picture"""
    dt = 5.0
    rho, h0, tau0, vel0, h1, tau1, vel1 = random_step(nstates, ndof)

    def ydot(y, t):
        w = t / dt
        H = (1.0 - w) * h0 + w * h1 - 1j * (((1.0 - w) * tau0 + w * tau1) @
                                            ((1.0 - w) * vel0 + w * vel1))
        return -1j * (H @ y - y @ H)

    ref = rk4(rho, ydot, 0.0, dt, 400)
    assert np.max(np.abs(ref - rho)) > 1e-2

    propagate_interpolated_rk4(rho, h0, tau0, vel0, h1, tau1, vel1, dt, 64)
    np.testing.assert_allclose(rho, ref, atol=1e-9)
    assert np.trace(rho) == pytest.approx(1.0, abs=1e-12)


@pytest.mark.parametrize("nbasis, nstates, ndof", [(2, 2, 1), (4, 4, 7), (9, 3, 2)])
def test_transform_gradient(nbasis, nstates, ndof):
    """Compare to the definition, including when there are fewer states than basis functions"""
    rng = np.random.default_rng(0)
    dV = symmetric(rng, ndof, nbasis, nbasis)
    coeff = np.linalg.qr(rng.normal(size=(nbasis, nbasis)))[0][:, :nstates]

    out = transform_gradient(dV, coeff)
    ref = np.einsum("ip,xij,jq->pqx", coeff, dV, coeff)
    assert out.shape == (nstates, nstates, ndof)
    np.testing.assert_allclose(out, ref, atol=1e-13)


@pytest.mark.parametrize("cls", [mudslide.SurfaceHoppingMD, mudslide.AugmentedFSSH,
                                 mudslide.Ehrenfest, mudslide.AdiabaticMD])
def test_last_velocity(cls):
    """last_velocity is the velocity from the previous step, not an alias of the current one"""
    if cls is mudslide.AdiabaticMD:
        model, state = mudslide.models.HarmonicModel([0.0], 0.0, [[0.01]], [2000.0]), []
    else:
        model, state = mudslide.models.TullySimpleAvoidedCrossing(), [0]
    traj = cls(model, [-1.0], [0.01], *state, dt=5.0, max_steps=3, report_file=None)
    log = traj.simulate()

    np.testing.assert_array_equal(traj.velocity, log[-1]["velocity"])
    np.testing.assert_array_equal(traj.last_velocity, log[-2]["velocity"])
    assert traj.velocity[0] != traj.last_velocity[0]
