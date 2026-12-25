#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Tests for the force and energy conservation in Ehrenfest dynamics"""

import numpy as np
import pytest
from scipy.integrate import solve_ivp

import mudslide

MODELS = mudslide.models.scattering_models
TOTAL_TIME = 960.0
START = {
    "simple": ([-3.0], [0.0075]),
    "dual": ([-3.0], [0.01]),
    "super": ([-3.0], [0.01]),
    "vibronic": ([0.1, 0.2, -0.1, 0.1, 0.3], [2e-3, -1e-3, 1e-3, 3e-3, 1e-3]),
}


def random_rho(nstates, seed=7):
    """density matrix of a random pure state"""
    rng = np.random.default_rng(seed)
    c = rng.normal(size=nstates) + 1j * rng.normal(size=nstates)
    return np.outer(c, c.conj()) / np.linalg.norm(c)**2


def run(name, dt):
    """run Ehrenfest dynamics from the ground state, and get the largest energy drift"""
    x0, v0 = START[name]
    traj = mudslide.Ehrenfest(MODELS[name](), x0, v0, 0, dt=dt,
                              max_steps=int(TOTAL_TIME / dt))
    energies = np.array([snap["energy"] for snap in traj.simulate()])
    return traj, np.max(np.abs(energies - energies[0]))


def exact(name):
    """integrate the wavefunction in the diabatic basis together with the nuclei"""
    model = MODELS[name]()
    x0, v0 = np.array(START[name][0]), np.array(START[name][1])
    ndof = len(x0)
    psi0 = np.linalg.eigh(model.V(x0))[1][:, 0]

    def ydot(t, y):  # pylint: disable=unused-argument
        x, v, psi = y[:ndof].real, y[ndof:2 * ndof].real, y[2 * ndof:]
        force = -np.real(np.einsum("i,xij,j->x", psi.conj(), model.dV(x), psi))
        return np.concatenate([v, force / model.mass, -1j * (model.V(x) @ psi)])

    y = solve_ivp(ydot, (0.0, TOTAL_TIME), np.concatenate([x0 + 0j, v0, psi0]),
                  rtol=1e-10, atol=1e-12).y[:, -1]
    x = y[:ndof].real
    coeff = np.linalg.eigh(model.V(x))[1]
    return x, y[ndof:2 * ndof].real, np.abs(coeff.T @ y[2 * ndof:])**2


@pytest.mark.parametrize("name", ["simple", "dual", "super", "vibronic", "shin-metiu"])
def test_force_is_trace(name):
    """force from the derivative couplings equals the trace with the full force matrix"""
    model = MODELS[name]()
    traj = mudslide.Ehrenfest(model, np.full(model.ndof, 0.3), np.zeros(model.ndof),
                              random_rho(model.nstates), state0=0, dt=1)
    electronics = model.update(traj.position)
    trace = np.real(np.einsum("ji,ijx->x", traj.rho, electronics.force_matrix))
    populations_only = sum(traj.rho[i, i].real * electronics.force(i)
                           for i in range(model.nstates))
    np.testing.assert_allclose(traj.force(electronics), trace, rtol=1e-8)
    assert np.linalg.norm(trace - populations_only) > 1e-2 * np.linalg.norm(trace)


@pytest.mark.parametrize("name", ["simple", "super"])
def test_force_does_not_depend_on_representation(name):
    """the same wavefunction gives the same force in either representation"""
    adiabatic, diabatic = MODELS[name](), MODELS[name](representation="diabatic")
    x = np.array([0.3])
    coeff = np.linalg.eigh(diabatic.V(x))[1]
    electronics = adiabatic.update(x)
    coeff *= np.sign(np.sum(coeff * electronics._reference, axis=0))
    rho = random_rho(adiabatic.nstates)

    forces = [
        mudslide.Ehrenfest(model, x, [0.0], r, state0=0, dt=1).force(model.update(x))
        for model, r in ((adiabatic, coeff.T @ rho @ coeff), (diabatic, rho))
    ]
    np.testing.assert_allclose(forces[0], forces[1], rtol=1e-10)


@pytest.mark.parametrize("name", sorted(START))
def test_converges_to_exact(name):
    """compare to an independent solution of the same equations"""
    x, v, populations = exact(name)
    traj, drift = run(name, 2.0)
    np.testing.assert_allclose(traj.position, x, atol=1e-2)
    np.testing.assert_allclose(traj.velocity, v, atol=2e-5)
    np.testing.assert_allclose(np.diag(traj.rho).real, populations, atol=5e-3)
    # energy is conserved, up to an error that depends on the time step
    assert drift < 3e-4
    assert run(name, 8.0)[1] / drift > 3.0
