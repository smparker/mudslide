#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Unit testing for YuccaModel

All but the first test need the Python module of yucca, which has to be built by hand, and are
skipped without it.
"""

import copy
import os
import sys

import numpy as np
import pytest
import yaml

import mudslide
from mudslide.exceptions import (ConfigurationError, ConvergenceError, MissingCouplingError,
                                 MissingForceError)
from mudslide.models import YuccaModel

# the ground state and the first two excited singlets of water, TDA-PBE/def2-SVP
WATER = """
pes:
  step: [scf, tda]
  states: [0, 1, 2]
scf:
  method: scf
  molecule: water.xyz
  basis: def2-svp
  df-basis: def2-svp-jkfit
  dft: {functional: pbe, grid level: 1}
tda:
  method: tda
  nstates: 4
"""

# a displacement of the atoms, and a direction to project forces and couplings on
MOVE = np.array([0.0, 0.01, 0.02, 0.0, 0.05, 0.0, -0.03, 0.0, 0.04])
PROBE = np.linspace(-1.0, 1.0, 9)


def test_yucca_not_installed(tmp_path, monkeypatch):
    """The module is loaded when a model is made, and the error says what is missing"""
    monkeypatch.setitem(sys.modules, "yucca", None)
    with pytest.raises(ConfigurationError, match="YUCCA_ENABLE_PYTHON"):
        YuccaModel("water.yml", run_dir=tmp_path)
    assert not os.listdir(tmp_path)


@pytest.fixture(name="make_model")
def fixture_make_model(tmp_path):
    """Make models of water that work in a temporary directory"""
    pytest.importorskip("yucca")
    (tmp_path / "water.yml").write_text(WATER)

    def make(**options):
        return YuccaModel(tmp_path / "water.yml", threads=1, run_dir=tmp_path, **options)

    return make


def test_results(make_model):
    """Energies, forces and couplings of two paths that take turns with one model

    The pinned values are those of yucca's own test of its Python module, which compared gradients
    and couplings with finite differences.
    """
    model = make_model()
    assert (model.nstates, model.ndof, model.dimensionality) == (3, 9, (3, 3))
    assert model.atom_types == ["o", "h", "h"]
    assert np.allclose(model.mass[[0, 2, 3, 8]] / 1822.888, [15.9949, 15.9949, 1.00783, 1.00783],
                       rtol=1e-5)

    x0 = model._position
    first = model.update(x0 + MOVE, gradients=[2], couplings=[(1, 0)])
    energies = first.energies.copy()
    other = model.update(x0 - MOVE)
    second = first.update(x0 + 2.0 * MOVE, electronics=first)
    other = other.update(x0 - 2.0 * MOVE, electronics=other)

    assert energies == pytest.approx([-76.2693506818, -75.9982457408, -75.9264328636], abs=5e-8)
    assert np.array_equal(first.energies, energies)
    assert np.array_equal(first.hamiltonian, np.diag(energies))
    assert np.array_equal(first._position, x0 + MOVE)
    assert first.force(2) @ PROBE == pytest.approx(0.1032432646, abs=5e-8)
    assert abs(first.derivative_coupling(0, 1) @ PROBE) == pytest.approx(0.4558750756, abs=2e-7)
    assert np.array_equal(first.derivative_coupling(0, 1), -first.derivative_coupling(1, 0))
    with pytest.raises(MissingForceError):
        first.force(0)
    with pytest.raises(MissingCouplingError):
        first.derivative_coupling(1, 2)

    # the second step continues its own path, whatever the model computed in between
    assert [m._reference.step for m in (first, second, other)] == [0, 1, 1]
    assert np.abs(second.step_overlap) == pytest.approx(
        np.array([[1.0, 0.0, 0.0], [0.0, 0.9985477351, 0.0444249859],
                  [0.0, 0.0440204842, 0.9985917230]]), abs=1e-7)
    assert second.force(1) @ PROBE == pytest.approx(0.1025323154, abs=5e-8)

    # <1|2> with the step before is about d_12 times the step: the sign and order of couplings
    assert second.step_overlap[1, 2] == pytest.approx(second.derivative_coupling(1, 2) @ MOVE,
                                                      abs=5e-4)

    # the forces are on the diagonal of the force matrix, which is symmetric
    matrix = second.force_matrix
    assert np.array_equal(matrix[1, 1], second.force(1))
    assert np.array_equal(matrix[1, 2], matrix[2, 1])
    gap = second.energies[1] - second.energies[2]
    assert np.allclose(matrix[1, 2], gap * second.derivative_coupling(1, 2), rtol=0.0, atol=1e-14)
    with pytest.raises(MissingForceError):
        _ = first.force_matrix

    # more at the same position, in the copy that asked for it only
    more = copy.copy(first)
    more.compute_additional(gradients=[1, 2], couplings=[])
    assert more.force(1).shape == (9,)
    assert np.array_equal(more.force(2), first.force(2))
    assert first._forces_available.tolist() == [False, False, True]
    more.compute_additional()
    assert np.all(more._derivative_couplings_available) and np.all(more._forces_available)


def test_surface_hopping(make_model, tmp_path):
    """Three steps with a hop from S2 to S1 in the first, for which the force on S1 is added"""
    model = make_model()
    velocity = np.array([0.0, 0.0, -2.0e-4, 1.0e-3, 0.0, 1.5e-3, -5.0e-4, 0.0, 1.0e-3])
    log = mudslide.YAMLTrace(base_name="water", location=str(tmp_path))
    traj = mudslide.SurfaceHoppingMD(model,
                                     model._position,
                                     velocity,
                                     2,
                                     tracer=log,
                                     dt=10.0,
                                     max_steps=3,
                                     zeta_list=[1.0e-9, 1.0],
                                     seed_sequence=1,
                                     report_every=0)
    traj.simulate()

    with open(tmp_path / "water-0-log_0.yaml", encoding="utf-8") as f:
        steps = yaml.safe_load(f)
    assert [s["active"] for s in steps] == [2, 1, 1, 1]
    assert [s["electronics"]["forces_available"] for s in steps] == [
        [False, False, True], [False, True, True], [False, True, False], [False, True, False]]
    assert [s["energy"] for s in steps] == pytest.approx(
        [-75.9192423807, -75.9192740020, -75.9191636782, -75.9190625066], abs=1e-7)

    records = [s["electronics"]["record"] for s in steps]
    assert [r["step"] for r in records] == [0, 1, 2, 3]
    assert [r["starts"][0]["start"] for r in records] == ["carried"] + 3 * ["extrapolated"]
    assert [s["earlier"] for s in records[3]["states"]] == [0, 1, 2]
    assert not any(r["warnings"] for r in records)

    # a deep-copied trajectory shares the points of its model, which never change
    copied = copy.deepcopy(traj)
    assert copied.electronics is not traj.electronics
    assert copied.electronics._reference is traj.electronics._reference


def test_work_directories(make_model, tmp_path):
    """Each model and each clone has a directory of its own, with the outputs that keep_output says"""
    model = make_model()
    others = [make_model(keep_output=-1), make_model(keep_output=2)]
    clone = others[1].clone()
    assert copy.deepcopy(model).workdir == model.workdir
    models = [model, *others, clone]
    assert [m.workdir for m in models] == [tmp_path / f"run_yucca-{n}" for n in range(4)]

    for m in models:
        step = m.update(m._position + MOVE, gradients=[], couplings=[])
        step.compute_additional(gradients=[0], couplings=[])
        step.update(m._position, electronics=step, gradients=[], couplings=[])
    files = [sorted(os.listdir(m.workdir)) for m in models]
    assert files == [["yucca.last", "yucca.reference"],
                     ["yucca.1", "yucca.2", "yucca.3", "yucca.reference"],
                     ["yucca.2", "yucca.3", "yucca.reference"], ["yucca.2", "yucca.3"]]
    assert "at step 1 of its path" in (clone.workdir / "yucca.3").read_text()


def test_not_converged(make_model, tmp_path):
    """An SCF that does not converge raises mudslide's error, which names the output"""
    (tmp_path / "hard.yml").write_text(
        WATER.replace("method: scf", "method: scf\n  convergence: {max iter: 2}"))
    make_model()
    with pytest.raises(ConvergenceError, match="run_yucca-1/yucca.reference") as error:
        YuccaModel(tmp_path / "hard.yml", threads=1, run_dir=tmp_path)
    assert "did not converge in 2 iterations" in str(error.value)
