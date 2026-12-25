#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Restarting must keep the electronic state signs consistent with the density matrix.

Eigenvectors are only defined up to a sign, which determines the signs of the derivative
couplings and of the coherences. A restarted trajectory recomputes the states from scratch.
"""

import warnings

import numpy as np
import pytest

import mudslide
from mudslide.math import state_signs_from_couplings

TOTAL_STEPS = 160
START = {
    "simple": ([-3.0], [0.01]),
    "dual": ([-3.0], [0.01]),
    "super": ([-3.0], [0.01]),
    "modelx": ([-9.0], [0.02]),
    "shin-metiu": ([-2.0], [5e-4]),
    "vibronic": ([0.1, 0.2, -0.1, 0.1, 0.3], [2e-3, -1e-3, 1e-3, 3e-3, 1e-3]),
}


class OwnSigns(mudslide.models.TullyDualAvoidedCrossing):
    """Stand-in for an ab initio code: tracks signs itself, starting from an arbitrary choice"""

    def __init__(self, start_sign):
        super().__init__()
        self.previous = np.array([[1.0, 0.0], [0.0, start_sign]])

    def compute(self, X, couplings=None, gradients=None, reference=None):
        super().compute(X, couplings=couplings, gradients=gradients, reference=self.previous)
        self.previous[:, :] = self._reference  # shared by all copies, like a work directory
        self._reference = None


def make(model, name, cls=mudslide.SurfaceHoppingMD, **options):
    x0, v0 = START[name]
    if cls is mudslide.SurfaceHoppingMD:
        options["zeta_list"] = [2.0]  # zeta > 1 prevents hops
    return cls(model, x0, v0, 0, dt=5, **options)


def restart(model, log, cls=mudslide.SurfaceHoppingMD, **options):
    if cls is mudslide.SurfaceHoppingMD:
        options["zeta_list"] = [2.0]
    return cls.restart(model, log, max_steps=TOTAL_STEPS, **options)


@pytest.mark.parametrize("cls", [mudslide.SurfaceHoppingMD, mudslide.Ehrenfest])
@pytest.mark.parametrize("name", sorted(START))
def test_restart_matches_uninterrupted(name, cls):
    """the full density matrix, including coherence signs, is unaffected by a restart"""
    models = mudslide.models.scattering_models
    reference = make(models[name](), name, cls, max_steps=TOTAL_STEPS)
    reference.simulate()

    for steps in (40, 80, 120):
        log = make(models[name](), name, cls, max_steps=steps).simulate()
        traj = restart(models[name](), log, cls)
        traj.simulate()
        np.testing.assert_allclose(traj.position, reference.position, atol=1e-9)
        np.testing.assert_allclose(traj.rho, reference.rho, atol=1e-9)


def test_restart_diabatic_representation():
    """diabatic states have no sign ambiguity, and no couplings to determine signs from"""

    def model():
        return mudslide.models.TullyDualAvoidedCrossing(representation="diabatic")

    reference = make(model(), "dual", max_steps=TOTAL_STEPS)
    reference.simulate()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        traj = restart(model(), make(model(), "dual", max_steps=80).simulate())
    traj.simulate()
    np.testing.assert_allclose(traj.rho, reference.rho, atol=1e-9)


def test_restart_from_yaml(tmp_path):
    """same, but with the log written to and read from disk"""
    model = mudslide.models.TullyDualAvoidedCrossing
    reference = make(model(), "dual", max_steps=TOTAL_STEPS)
    reference.simulate()

    trace = mudslide.YAMLTrace(location=str(tmp_path), log_pitch=64)
    make(model(), "dual", max_steps=80, trace_every=20, tracer=trace).simulate()
    log = mudslide.load_log(str(tmp_path / trace.main_log))
    traj = restart(model(), log, trace_every=20)
    traj.simulate()
    np.testing.assert_allclose(traj.rho, reference.rho, atol=1e-9)


@pytest.mark.parametrize("restart_sign", [1.0, -1.0])
def test_restart_model_that_ignores_reference(restart_sign):
    """for models that choose their own signs, the density matrix has to adapt instead"""
    reference = make(OwnSigns(1.0), "dual", max_steps=TOTAL_STEPS)
    reference.simulate()

    log = make(OwnSigns(1.0), "dual", max_steps=80).simulate()
    traj = restart(OwnSigns(restart_sign), log)
    traj.simulate()
    np.testing.assert_allclose(np.abs(traj.rho), np.abs(reference.rho), atol=1e-9)


def test_restart_uses_given_electronics():
    """electronics passed by the caller are not recomputed"""
    model = mudslide.models.TullyDualAvoidedCrossing()
    first = make(model, "dual", max_steps=80)
    log = first.simulate()
    traj = restart(model, log, electronics=first.electronics)
    assert traj.electronics is first.electronics


def test_signs_through_intermediate_state():
    """states without a direct coupling are related through the others"""
    signs = np.array([1.0, -1.0, -1.0, 1.0])
    d = np.zeros([4, 4, 2])
    for i, j, val in [(0, 2, 1e-200), (2, 1, 3.0), (1, 3, 1e-3)]:
        d[i, j] = [val, -2.0 * val]
        d[j, i] = -d[i, j]
    out, groups = state_signs_from_couplings(d, d * np.outer(signs, signs)[:, :, np.newaxis])
    np.testing.assert_array_equal(out, signs)
    assert len(set(groups)) == 1


def test_uncoupled_states_are_reported():
    """if signs cannot be determined but matter, say so"""

    class Uncoupled(mudslide.models.DiabaticModel_):
        """two states that never couple"""

        def __init__(self):
            super().__init__(nstates=2, ndof=1)
            self.mass = np.array([2000.0])

        def V(self, X):
            return np.diag([0.0, 0.1])

        def dV(self, X):
            return np.zeros([1, 2, 2])

    def run(rho0):
        traj = mudslide.SurfaceHoppingMD(Uncoupled(), [0.0], [0.01], rho0, state0=0, dt=5,
                                         max_steps=3)
        return mudslide.SurfaceHoppingMD.restart(Uncoupled(), traj.simulate(), max_steps=5)

    with pytest.warns(UserWarning, match="sign"):
        run(np.full([2, 2], 0.5, dtype=np.complex128))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        run(np.diag([0.5, 0.5]).astype(np.complex128))  # no coherence, so nothing to warn about


def compare_afssh_restart(model, restart_model, log_and_load, **options):
    """run A-FSSH with and without a restart, using the same random numbers"""
    x0, v0 = [-5.0], [0.004]
    options = {"dt": 10, "seed_sequence": 1, **options}
    reference = mudslide.AugmentedFSSH(model(), x0, v0, 0, max_steps=700, **options)
    reference.simulate()
    # make sure that this is not trivial
    assert "collapse" in reference.tracer.events
    assert np.linalg.norm(reference.delR) > 0.0

    for steps in (300, 500):
        tracer = log_and_load[0]()
        first = mudslide.AugmentedFSSH(model(), x0, v0, 0, max_steps=steps, tracer=tracer,
                                       **options)
        first.simulate()
        assert np.linalg.norm(first.delR) > 0.0
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            traj = mudslide.AugmentedFSSH.restart(restart_model(), log_and_load[1](first.tracer),
                                                  max_steps=700, **options)
        traj.random_state = first.random_state  # the random stream is not logged
        traj.simulate()

        assert traj.state == reference.state
        np.testing.assert_allclose(traj.position, reference.position, atol=1e-8)
        np.testing.assert_allclose(np.abs(traj.rho), np.abs(reference.rho), atol=1e-8)
        for moment, ref in ((traj.delR, reference.delR), (traj.delP, reference.delP)):
            np.testing.assert_allclose(np.abs(moment), np.abs(ref), atol=1e-8)


in_memory = (lambda: "default", lambda log: log)


@pytest.mark.parametrize("moments", ["matrix", "diagonal"])
@pytest.mark.parametrize("version", ["2012", "2016"])
def test_afssh_restart(version, moments):
    """moments and collapses continue as if there was no restart, for three states"""
    model = mudslide.models.scattering_models["models"]
    compare_afssh_restart(model, model, in_memory, afssh_version=version,
                          augmented_moments=moments)


@pytest.mark.parametrize("version", ["2012", "2016"])
def test_afssh_restart_from_yaml(version, tmp_path):
    """same, but with the log written to and read from disk"""
    model = mudslide.models.scattering_models["models"]
    yaml_log = (lambda: mudslide.YAMLTrace(location=str(tmp_path), log_pitch=64),
                lambda log: mudslide.load_log(str(tmp_path / log.main_log)))
    compare_afssh_restart(model, model, yaml_log, afssh_version=version, trace_every=20)


@pytest.mark.parametrize("version", ["2011", "2012"])
@pytest.mark.parametrize("restart_sign", [1.0, -1.0])
def test_afssh_restart_model_that_ignores_reference(restart_sign, version):
    """signs of the moment matrices follow those of the electronic states"""
    first = mudslide.AugmentedFSSH(OwnSigns(1.0), [-1.0], [0.01], 0, dt=5, max_steps=30,
                                   afssh_version=version)
    log = first.simulate()
    for moment in (first.delR, first.delP):
        assert abs(moment[0, 0, 1]) > 0.0
    traj = mudslide.AugmentedFSSH.restart(OwnSigns(restart_sign), log, afssh_version=version)
    sign = np.sign(traj.electronics.derivative_coupling_tensor[0, 1, 0] /
                   first.electronics.derivative_coupling_tensor[0, 1, 0])
    signs = np.array([[1.0, sign], [sign, 1.0]])
    assert sign == restart_sign
    np.testing.assert_allclose(traj.rho, first.rho * signs)
    np.testing.assert_allclose(traj.delR, first.delR * signs)
    np.testing.assert_allclose(traj.delP, first.delP * signs)


def test_afssh_restart_with_other_settings():
    """logs without moments, or with another kind of moments, are reported"""
    model = mudslide.models.TullyDualAvoidedCrossing

    def run(version):
        traj = mudslide.AugmentedFSSH(model(), [-1.0], [0.01], 0, dt=5, max_steps=30,
                                      afssh_version=version)
        return traj, traj.simulate()

    first, log = run("2012")
    with pytest.warns(UserWarning, match="matrix A-FSSH moments"):
        traj = mudslide.AugmentedFSSH.restart(model(), log, afssh_version="2016")
    np.testing.assert_allclose(traj.delP[0], np.diag(np.diag(first.delP[0]).real))

    first, log = run("2016")
    with pytest.warns(UserWarning, match="diagonal A-FSSH moments"):
        traj = mudslide.AugmentedFSSH.restart(model(), log, afssh_version="2012")
    np.testing.assert_allclose(traj.delP, first.delP)

    log = mudslide.SurfaceHoppingMD(model(), [-1.0], [0.01], 0, dt=5, max_steps=30).simulate()
    with pytest.warns(UserWarning, match="does not contain A-FSSH moments"):
        traj = mudslide.AugmentedFSSH.restart(model(), log)
    np.testing.assert_array_equal(traj.delP, 0.0)
