# -*- coding: utf-8 -*-
"""Tests for the generic ASE calculator wrapper"""

import copy

import numpy as np
import pytest

import mudslide
from mudslide.constants import angstrom_to_bohr, eVtoHartree
from mudslide.units import fs

ase = pytest.importorskip("ase")
from ase import Atoms
from ase.calculators.lj import LennardJones


def argon3():
    atoms = Atoms("Ar3", positions=[[0, 0, 0], [3.9, 0, 0], [1.9, 3.3, 0.3]])
    atoms.calc = LennardJones(epsilon=0.01, sigma=3.4, rc=20.0)
    return atoms


def test_energy_and_force_units():
    atoms = argon3()
    model = mudslide.models.ASEModel(atoms)
    X = atoms.get_positions().reshape(-1) * angstrom_to_bohr
    assert np.allclose(model._position, X)
    model.compute(X)

    assert np.isclose(model.hamiltonian[0, 0], atoms.get_potential_energy() / eVtoHartree)
    # the force is minus the gradient of the energy in atomic units
    h = 1e-4
    for dof in [0, 4, 8]:
        Xp, Xm = np.copy(X), np.copy(X)
        Xp[dof] += h
        Xm[dof] -= h
        model.compute(Xp)
        ep = model.hamiltonian[0, 0]
        model.compute(Xm)
        em = model.hamiltonian[0, 0]
        model.compute(X)
        assert np.isclose(model.force(0)[dof], -(ep - em) / (2 * h), rtol=1e-5)


def test_masses_and_types():
    model = mudslide.models.ASEModel(argon3())
    assert model.atom_types == ["ar", "ar", "ar"]
    assert model.ndof == 9
    assert np.allclose(model.mass, 39.948 * mudslide.constants.amu_to_au, rtol=1e-3)


def test_requires_calculator():
    with pytest.raises(mudslide.exceptions.ConfigurationError):
        mudslide.models.ASEModel(Atoms("Ar", positions=[[0, 0, 0]]))
    atoms = Atoms("Ar2", positions=[[0, 0, 0], [4, 0, 0]])
    model = mudslide.models.ASEModel(atoms, calculator=LennardJones())
    model.compute(model._position)


def test_clone_is_independent():
    model = mudslide.models.ASEModel(argon3())
    model.compute(model._position)
    other = model.clone()
    assert other.atoms is not model.atoms
    X = np.copy(model._position)
    X[0] += 0.3
    other.compute(X)
    assert not np.isclose(other.hamiltonian[0, 0], model.hamiltonian[0, 0])
    assert np.isclose(model.hamiltonian[0, 0], argon3().get_potential_energy() / eVtoHartree)
    assert copy.deepcopy(model).atoms is not model.atoms


def test_adiabatic_dynamics_conserves_energy():
    model = mudslide.models.ASEModel(argon3())
    X = np.copy(model._position)
    V = mudslide.math.boltzmann_velocities(model.mass, temperature=30.0, coords=X, seed=1)
    traj = mudslide.AdiabaticMD(model, X, V, tracer="memory", dt=20.0 * fs, max_steps=200)
    model.compute(X)
    E0 = model.hamiltonian[0, 0] + traj.kinetic_energy()
    traj.simulate()
    assert abs(traj.total_energy() - E0) < 1e-6
