#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Unit testing for excited state QM/MM (Turbomole + OpenMM)"""

import numpy as np
import os
import shutil
import pytest

import mudslide
from mudslide.units import fs

openmm = pytest.importorskip("openmm")
openmm_app = pytest.importorskip("openmm.app")

testdir = os.path.dirname(__file__)
_refdir = os.path.join(testdir, "ref")
_checkdir = os.path.join(testdir, "checks")


def build_qmmm():
    """QM water (S0, S1, S2) embedded in five MM waters"""
    qm = mudslide.models.TMModel([0, 1, 2])
    pdb_qm = openmm.app.PDBFile('water_qm.pdb')

    modeller = openmm.app.Modeller(pdb_qm.topology, pdb_qm.positions)
    pdb_mm = openmm.app.PDBFile('water_five.pdb')
    modeller.add(pdb_mm.topology, pdb_mm.positions)

    ff = openmm.app.ForceField('amber14-all.xml', 'amber14/tip3pfb.xml')
    system = ff.createSystem(modeller.topology,
                             nonbondedMethod=openmm.app.NoCutoff,
                             constraints=None,
                             rigidWater=False,
                             removeCMMotion=False)
    mm = mudslide.models.OpenMM(modeller, ff, system)

    return mudslide.models.QMMM(qm, mm)


@pytest.mark.skipif(not (mudslide.models.openmm_model.openmm_is_installed()
                         and mudslide.models.turbomole_model.turbomole_is_installed_or_prefixed()),
                    reason="Turbomole and OpenMM must be installed")
class TestQMMMExcited:
    """Test Suite for excited state QM/MM"""

    testname = "qmmm_h2o6_es"

    def setup_class(self):
        self.refdir = os.path.join(_refdir, self.testname)
        self.rundir = os.path.join(_checkdir, self.testname)

        if os.path.isdir(self.rundir):
            shutil.rmtree(self.rundir)
        os.makedirs(self.rundir, exist_ok=True)

        self.origin = os.getcwd()

        os.chdir(self.rundir)
        with os.scandir(self.refdir) as it:
            for fil in it:
                if fil.name.endswith(".input") and fil.is_file():
                    filename = fil.name[:-6]
                    shutil.copy(os.path.join(self.refdir, fil.name), filename)

    def teardown_class(self):
        os.chdir(self.origin)

    def test_single_point(self):
        qmmm = build_qmmm()
        qmmm.compute(qmmm._position)

        Eref = [-76.30619559, -76.03134213, -75.95948421]
        assert np.allclose(np.diag(qmmm.hamiltonian), Eref, atol=1e-5)
        # the MM energy only shifts the diagonal
        assert np.allclose(qmmm.hamiltonian, np.diag(np.diag(qmmm.hamiltonian)))

        # forces on QM atoms (oxygen z) and on the first MM oxygen
        assert np.isclose(qmmm.force(2)[2], -0.13934037, atol=1e-4)
        assert np.allclose(qmmm.force(2)[9:12], [0.01611356, 0.02778922, -0.00288313],
                           atol=1e-4)
        assert np.allclose(qmmm.force(1)[9:12], [0.0161857, 0.02778729, -0.00290728], atol=1e-4)

        # derivative couplings are only determined up to a sign
        dc01 = qmmm.derivative_coupling(0, 1)
        assert np.isclose(abs(dc01[1]), 0.4148427, atol=1e-4)
        assert np.allclose(np.abs(dc01[9:12]), [0.00007377, 0.00008457, 0.00014849], atol=1e-5)
        dc12 = qmmm.derivative_coupling(1, 2)
        assert np.isclose(abs(dc12[0]), 1.486305, atol=1e-4)
        assert np.allclose(np.abs(dc12[9:12]), [0.00167264, 0.00198957, 0.00392493], atol=1e-5)

    def test_forces_match_finite_difference(self):
        """Excited state forces are the gradient of the QM/MM energy, on QM and MM atoms

        This depends on the integration grid being fine enough for the TDDFT gradient to be
        consistent with the energy (the control files use a numbered grid with weight
        derivatives rather than a coarse m-grid).
        """
        qmmm = build_qmmm()
        X0 = np.copy(qmmm._position)
        qmmm.compute(X0)
        forces = np.copy(qmmm._force)

        h = 1e-3
        for dof in [2, 9]:  # z of the QM oxygen, x of the first MM oxygen
            energies = []
            for sign in [1.0, -1.0]:
                X = np.copy(X0)
                X[dof] += sign * h
                qmmm.compute(X)
                energies.append(np.diag(qmmm.hamiltonian).copy())
            fd = -(energies[0] - energies[1]) / (2 * h)
            assert np.allclose(fd, forces[:, dof], atol=2e-5)

    def test_translational_invariance(self):
        """Forces and couplings summed over QM atoms and point charges must vanish.

        This also checks that the couplings on the point charges have the same phase
        as the couplings on the QM atoms.
        """
        qmmm = build_qmmm()
        qmmm.compute(qmmm._position)

        for s in range(qmmm.nstates):
            assert np.allclose(qmmm.force(s).reshape(-1, 3).sum(axis=0), 0.0, atol=1e-6)
        for i, j in [(0, 1), (0, 2), (1, 2)]:
            dc = qmmm.derivative_coupling(i, j)
            assert np.allclose(dc.reshape(-1, 3).sum(axis=0), 0.0, atol=1e-6)
            # the QM part alone is not invariant, so the point charge part has to be there
            assert np.abs(dc[:9].reshape(-1, 3).sum(axis=0)).max() > 1e-5

    def test_compute_additional(self):
        qmmm = build_qmmm()
        X = qmmm._position
        qmmm.compute(X)
        F_ref = np.copy(qmmm._force)
        dc_ref = np.copy(qmmm._derivative_coupling)

        # only the ground state at first, so S2 is missing
        partial = qmmm.update(X, gradients=[0])
        assert partial._forces_available[0]
        assert not partial._forces_available[2]
        with pytest.raises(mudslide.exceptions.MissingForceError):
            partial.force(2)

        partial.compute_additional(gradients=[2])
        assert partial._forces_available[2]
        # state dependent forces on the point charges must come along
        assert np.allclose(partial.force(2), F_ref[2], atol=1e-4)
        assert np.allclose(partial._force, F_ref, atol=1e-4)
        assert np.allclose(partial._derivative_coupling, dc_ref, atol=1e-4)

    def test_short_dynamics(self):
        """Total energy on S1 is conserved, to second order in the time step

        With velocity Verlet, halving the time step cuts the energy error by about four, so
        the error extrapolated to a time step of zero should vanish. It does not if the forces
        on the QM atoms are not the gradient of the energy. The MM atoms hardly move in such a
        short time: test_forces_match_finite_difference covers the forces on them.
        """

        def energy_change(dt, nsteps):
            qmmm = build_qmmm()
            X = qmmm._position
            v = mudslide.math.boltzmann_velocities(qmmm.mass,
                                                   temperature=100.0,
                                                   coords=X,
                                                   seed=1234)

            traj = mudslide.SurfaceHoppingMD(qmmm,
                                             X,
                                             v,
                                             1,
                                             tracer="yaml",
                                             dt=dt * fs,
                                             max_steps=nsteps,
                                             seed_sequence=1234)
            qmmm.compute(X)
            E0 = qmmm.hamiltonian[1, 1] + traj.kinetic_energy()
            traj.simulate()

            assert traj.nsteps == nsteps
            assert traj.state == 1
            return traj.total_energy() - E0

        coarse = energy_change(0.5, 3)
        fine = energy_change(0.25, 6)
        assert abs(coarse) < 7e-4
        assert abs(4.0 * fine - coarse) / 3.0 < 1e-5

    def test_clone(self):
        """A clone owns its own Turbomole directory and OpenMM context"""
        qmmm = build_qmmm()
        X = np.copy(qmmm._position)
        qmmm.compute(X)

        other = qmmm.clone()
        assert other._qm_model.control.workdir != qmmm._qm_model.control.workdir
        assert other._mm_model._simulation is not qmmm._mm_model._simulation
        assert other._mm_model._system is not qmmm._mm_model._system
        assert np.allclose(other.hamiltonian, qmmm.hamiltonian)
        assert np.allclose(other._force, qmmm._force)

        # moving the clone does not touch the original, and the same geometry gives
        # the same answer (so the clone also has the QM interactions removed from MM)
        Xmoved = np.copy(X)
        Xmoved[0] += 0.05
        other.compute(Xmoved)
        assert not np.allclose(other.hamiltonian, qmmm.hamiltonian)
        assert np.allclose(qmmm._position, X)

        other.compute(X)
        assert np.allclose(other.hamiltonian, qmmm.hamiltonian, atol=1e-8)
        assert np.allclose(other._force, qmmm._force, atol=1e-6)
