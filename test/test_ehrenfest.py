#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Tests for the force, energy conservation, and outcomes in Ehrenfest dynamics"""

import numpy as np
import pytest
from scipy.integrate import solve_ivp

import mudslide
from mudslide.exceptions import ConfigurationError
from mudslide.surface_hopping_propagator import SHVVPropagator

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
    np.testing.assert_allclose(traj.position, x, atol=5e-4)
    np.testing.assert_allclose(traj.velocity, v, atol=5e-6)
    np.testing.assert_allclose(np.diag(traj.rho).real, populations, atol=5e-4)
    assert drift < 1e-5
    # errors are second order, so this would be 16 for small time steps
    coarse, coarse_drift = run(name, 8.0)
    assert coarse_drift / drift > 10.0
    assert np.linalg.norm(coarse.position - x) / np.linalg.norm(traj.position - x) > 10.0


def test_average_density_matrix():
    """compare to an average over many small steps"""
    model = MODELS["super"]()
    traj = mudslide.Ehrenfest(model, [0.3], [0.01], random_rho(3), state0=0, dt=40)
    traj.last_velocity = traj.velocity.copy()
    electronics = model.update(traj.position)
    average = traj.average_density_matrix(electronics, electronics)

    H = traj.hamiltonian_propagator(electronics, electronics)
    eps, co = np.linalg.eigh(H)
    reference = np.zeros([3, 3], dtype=np.complex128)
    nsteps = 2000
    for t in (np.arange(nsteps) + 0.5) * traj.dt / nsteps:
        U = (co * np.exp(-1j * eps * t)) @ co.conj().T
        reference += U @ traj.rho @ U.conj().T / nsteps
    np.testing.assert_allclose(average, reference, atol=1e-7)
    assert np.linalg.norm(average - traj.rho) > 0.1


class LargeGap(mudslide.models.DiabaticModel_):
    """Coherences oscillate with a period of 21, while the nuclei are slow"""

    def __init__(self):
        super().__init__(nstates=2, ndof=1)
        self.mass = np.array([2000.0])

    def V(self, X):
        return np.array([[0.01 * X[0]**2, 0.05 * X[0]], [0.05 * X[0], 0.3 + 0.02 * X[0]**2]])

    def dV(self, X):
        return np.array([[[0.02 * X[0], 0.05], [0.05, 0.04 * X[0]]]])


def test_time_step_similar_to_coherence_period():
    """fast coherences do not disturb the nuclei"""

    def drift(propagator=None):
        traj = mudslide.Ehrenfest(LargeGap(), [0.5], [0.002], np.full([2, 2], 0.5 + 0j),
                                  state0=0, dt=20, max_steps=100)
        if propagator is not None:
            traj.propagator = propagator
        energies = np.array([snap["energy"] for snap in traj.simulate()])
        return np.max(np.abs(energies - energies[0]))

    # without averaging, the force has the density matrix from the start of the step
    assert drift() < 0.2 * drift(SHVVPropagator())


@pytest.mark.parametrize("trace_type", ["memory", "yaml"])
def test_batch_outcomes_are_populations(trace_type, tmp_path):
    """the active state never changes, so it says nothing about the outcome"""
    options = {"location": str(tmp_path)} if trace_type == "yaml" else {}
    batch = mudslide.BatchedTraj(
        MODELS["simple"](),
        mudslide.TrajGenConst(np.array([-5.0]), np.array([0.0075]), 0),
        trajectory_type=mudslide.Ehrenfest,
        samples=2,
        dt=10,
        bounds=[[-6.0], [6.0]],
        tracemanager=mudslide.TraceManager(trace_type, trace_kwargs=options))
    results = batch.compute()

    populations = np.diag(results[0][-1]["density_matrix"]).real
    assert 0.1 < populations[1] < 0.9
    assert results[0][-1]["position"][0] > 0.0
    np.testing.assert_allclose(results.outcomes, np.array([[0.0, 0.0], populations]).T)
    np.testing.assert_allclose(results.counts().sum(), 2.0)


def test_outcome_type_for_surface_hopping():
    """surface hopping counts active states, unless asked for populations"""
    options = {"rho0": np.diag([0.25, 0.75]).astype(complex), "state0": 1, "dt": 1,
               "max_steps": 1}
    for outcome_type, expected in ((None, [0.0, 1.0]), ("populations", [0.25, 0.75])):
        if outcome_type is not None:
            options["outcome_type"] = outcome_type
        traj = mudslide.SurfaceHoppingMD(MODELS["simple"](), [9.0], [0.0], **options)
        np.testing.assert_allclose(traj.simulate().outcome()[:, 1], expected, atol=1e-6)

    options["outcome_type"] = "invalid"
    with pytest.raises(ConfigurationError, match="outcome_type"):
        mudslide.SurfaceHoppingMD(MODELS["simple"](), [9.0], [0.0], **options)
