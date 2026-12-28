#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Unit testing for the solvation helpers"""

import importlib.util
import os

import numpy as np
import pytest

import mudslide
from mudslide.exceptions import ConfigurationError

openmm = pytest.importorskip("openmm")
openmm_app = pytest.importorskip("openmm.app")
solvate = pytest.importorskip("mudslide.solvate")
unit = openmm.unit


def water_modeller():
    """A single water in the middle of nowhere, as the solute"""
    top = openmm_app.Topology()
    chain = top.addChain()
    res = top.addResidue("HOH", chain)
    atoms = [top.addAtom(name, openmm_app.Element.getBySymbol(el), res)
             for name, el in [("O", "O"), ("H1", "H"), ("H2", "H")]]
    top.addBond(atoms[0], atoms[1])
    top.addBond(atoms[0], atoms[2])
    xyz = np.array([[0.0, 0.0, 0.0], [0.9572, 0.0, 0.0], [-0.24, 0.927, 0.0]])
    return openmm_app.Modeller(top, xyz * 0.1 * unit.nanometer)


def positions(modeller):
    return np.array(modeller.positions.value_in_unit(unit.angstrom))


def test_solvate_sphere():
    modeller = water_modeller()
    center = positions(modeller).mean(axis=0)
    n = solvate.solvate_sphere(modeller, radius=9.0, center=center)

    assert modeller.topology.getNumResidues() == n + 1
    assert modeller.topology.getNumAtoms() == 3 * (n + 1)

    # solute stays first and untouched
    xyz = positions(modeller)
    assert np.allclose(xyz[0], 0.0)
    assert [a.name for a in list(modeller.topology.atoms())[:3]] == ["O", "H1", "H2"]

    # about the density of water (30 A^3 per molecule), with some room for the solute
    expected = 4.0 / 3.0 * np.pi * 9.0**3 / 30.0
    assert 0.8 * expected < n < 1.1 * expected

    # whole molecules within the radius, not overlapping the solute
    res_atoms = [[a.index for a in r.atoms()] for r in modeller.topology.residues()]
    for atoms in res_atoms[1:]:
        assert np.linalg.norm(xyz[atoms[0]] - center) < 9.0 + 1.0
        assert np.linalg.norm(xyz[atoms][:, None, :] - xyz[:3][None], axis=2).min() >= 0.8 - 1e-8


def test_solvate_no_overlap_between_tiles():
    """A sphere bigger than the box has to be filled from several periodic images"""
    modeller = water_modeller()
    n = solvate.solvate_sphere(modeller, radius=14.0, center=[0.0, 0.0, 0.0])
    xyz = positions(modeller)
    oxygens = xyz[3::3]  # solvent only: the solute is allowed to be close
    d = np.linalg.norm(oxygens[:, None, :] - oxygens[None, :, :], axis=2)
    d[np.diag_indices(len(oxygens))] = np.inf
    assert d.min() > 2.0  # no two waters on top of each other
    # bulk water is 0.0334 molecules/A^3: the box tiles fit, so nothing is lost at the seams
    assert n > 0.9 * 4.0 / 3.0 * np.pi * 14.0**3 * 0.0334


def test_unknown_solvent():
    with pytest.raises(ConfigurationError):
        solvate.solvate_sphere(water_modeller(), 5.0, solvent="not-a-solvent")


def test_select_shell_and_restraints():
    modeller = water_modeller()
    center = [0.0, 0.0, 0.0]
    solvate.solvate_sphere(modeller, radius=9.0, center=center)

    shell = solvate.select_shell(modeller, center, inner_radius=6.0, first_residue=1)
    xyz = positions(modeller)
    assert len(shell) > 0 and len(shell) % 3 == 0
    assert 0 not in shell  # solute never in the shell
    assert np.linalg.norm(xyz[shell[0]]) > 5.0
    inner = sorted(set(range(3, modeller.topology.getNumAtoms())) - set(shell))
    assert np.linalg.norm(xyz[inner][::3], axis=1).max() < 6.5

    ff = openmm_app.ForceField('amber14-all.xml', 'amber14/tip3pfb.xml')
    system = ff.createSystem(modeller.topology,
                             nonbondedMethod=openmm_app.NoCutoff,
                             constraints=None,
                             rigidWater=False,
                             removeCMMotion=False)
    solvate.add_position_restraints(system, modeller.positions, shell, k=2000.0)

    integrator = openmm.VerletIntegrator(0.001)
    sim = openmm_app.Simulation(modeller.topology, system, integrator,
                                openmm.Platform.getPlatformByName("Reference"))

    def restraint_energy(pos):
        sim.context.setPositions(pos)
        group_state = sim.context.getState(getEnergy=True)
        return group_state.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole)

    e0 = restraint_energy(modeller.positions)
    moved = np.array(modeller.positions.value_in_unit(unit.nanometer))
    moved[shell[0]] += [0.1, 0.0, 0.0]
    e1 = restraint_energy(moved * unit.nanometer)
    assert e1 - e0 > 0.5 * 2000.0 * 0.1**2 - 50  # restraint plus a modest force field response


@pytest.mark.skipif(not mudslide.models.openmm_model.openmm_is_installed(),
                    reason="OpenMM must be installed")
def test_qmmm_accepts_restraints_on_mm_atoms_only():
    class FakeQM:
        """Just enough of a QM model for the region checks"""
        ndof = 9
        nstates = 1
        atom_types = ["o", "h", "h"]
        _position = np.zeros(9)

    modeller = water_modeller()
    solvate.solvate_sphere(modeller, radius=6.0, center=[0.0, 0.0, 0.0])
    ff = openmm_app.ForceField('amber14-all.xml', 'amber14/tip3pfb.xml')

    def make(restrained):
        system = ff.createSystem(modeller.topology,
                                 nonbondedMethod=openmm_app.NoCutoff,
                                 constraints=None,
                                 rigidWater=False,
                                 removeCMMotion=False)
        solvate.add_position_restraints(system, modeller.positions, restrained)
        return mudslide.models.OpenMM(modeller, ff, system)

    qmmm = mudslide.models.QMMM.__new__(mudslide.models.QMMM)
    qmmm._mm_model = make([3, 4, 5])
    qmmm.remove_qm_interactions([0, 1, 2])  # fine

    qmmm._mm_model = make([0, 3])
    with pytest.raises(ConfigurationError):
        qmmm.remove_qm_interactions([0, 1, 2])


def test_droplet_example_freezes_solute():
    """The droplet example equilibrates the solvent around the geometry that QM/MM starts from

    QMMM puts the QM atoms at the Turbomole geometry, so if they move while the solvent is
    equilibrated, the solvent ends up around the wrong geometry.
    """
    example = os.path.join(os.path.dirname(__file__), "..", "examples", "qmmm_uracil_droplet")
    spec = importlib.util.spec_from_file_location("qmmm_droplet",
                                                  os.path.join(example, "qmmm_droplet.py"))
    droplet = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(droplet)

    pdb = openmm_app.PDBFile(os.path.join(example, "uracil.pdb"))
    modeller = openmm_app.Modeller(pdb.topology, pdb.positions)
    solute = list(range(droplet.NQM))
    start = positions(modeller)
    solvate.solvate_sphere(modeller, radius=8.0, center=start.mean(axis=0))
    before = positions(modeller)

    ff = openmm_app.ForceField('amber14-all.xml', 'amber14/tip3pfb.xml',
                               os.path.join(example, "uracil.xml"))
    system = ff.createSystem(modeller.topology,
                             nonbondedMethod=openmm_app.NoCutoff,
                             constraints=None,
                             rigidWater=False,
                             removeCMMotion=False)
    modeller.positions = droplet.equilibrate(modeller, system, qm_atoms=solute, nsteps=100)
    after = positions(modeller)

    assert np.allclose(after[solute], start, atol=1e-5)
    assert np.abs(after - before)[len(solute):].max() > 0.1  # the solvent did move
    # the masses in the system used for QM/MM are untouched
    assert all(system.getParticleMass(i) > 0.0 * unit.dalton for i in solute)
