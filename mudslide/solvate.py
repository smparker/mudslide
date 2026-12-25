# -*- coding: utf-8 -*-
"""Helpers for building solvated QM/MM systems with OpenMM

The typical workflow is

1. Start with an :class:`openmm.app.Modeller` holding the QM molecule(s).
2. :func:`solvate_sphere` fills a sphere around the solute with solvent molecules.
3. :func:`select_shell` picks the atoms in the outermost solvent layer(s).
4. Create the OpenMM ``System`` and call :func:`add_position_restraints` to hold that outer
   shell in place, which keeps a droplet in vacuum together.

All distances in this module are in angstrom, as in PDB files.
"""

from __future__ import annotations

import os
from typing import Any, Optional, Sequence

import numpy as np

from .exceptions import ConfigurationError
from .periodic_table import masses

try:
    import openmm
    import openmm.app
    import openmm.unit
    OPENMM_INSTALLED = True
except ImportError:
    OPENMM_INSTALLED = False

#: pre-equilibrated periodic boxes of solvent distributed with mudslide
SOLVENTS = {"water": "water_box.pdb"}
_DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")


def _require_openmm() -> None:
    if not OPENMM_INSTALLED:
        raise ConfigurationError("mudslide.solvate requires OpenMM")


def solvent_path(solvent: str) -> str:
    """Path to a solvent box: either the name of a packaged solvent or a PDB file path

    A solvent file is a PDB of a periodic box of solvent (it must have a CRYST1 record)
    made of whole molecules, one residue per molecule.
    """
    if solvent in SOLVENTS:
        return os.path.join(_DATA_DIR, SOLVENTS[solvent])
    if os.path.isfile(solvent):
        return solvent
    raise ConfigurationError(
        f"Unknown solvent '{solvent}': use one of {sorted(SOLVENTS)} or the path to a PDB file")


def _angstrom(positions: Any) -> np.ndarray:
    """OpenMM positions as an (n, 3) array in angstrom"""
    return np.array(positions.value_in_unit(openmm.unit.angstrom), dtype=float).reshape(-1, 3)


def _residue_centers(topology: Any, xyz: np.ndarray) -> np.ndarray:
    """Mass weighted center of every residue"""
    centers = np.zeros([topology.getNumResidues(), 3])
    for ires, res in enumerate(topology.residues()):
        idx = [atom.index for atom in res.atoms()]
        m = np.array([masses[atom.element.symbol.lower()] for atom in res.atoms()])
        centers[ires] = (m[:, None] * xyz[idx]).sum(axis=0) / m.sum()
    return centers


def _residue_atoms(topology: Any) -> list[list[int]]:
    return [[atom.index for atom in res.atoms()] for res in topology.residues()]


def solvate_sphere(modeller: Any,
                   radius: float,
                   center: Optional[Sequence[float]] = None,
                   solvent: str = "water",
                   min_distance: float = 0.8) -> int:
    """Add solvent molecules to a Modeller to fill a sphere

    The solvent box (see :func:`solvent_path`) is tiled to cover the sphere, whole molecules
    whose center lies within ``radius`` of ``center`` are kept, and any molecule with an atom
    closer than ``min_distance`` to an atom of the solute (the atoms in the Modeller when this
    is called) is discarded. Solvent residues are appended after the existing atoms, so the
    solute keeps its atom order.

    Periodic images of the solvent box fit together, so no solvent-solvent overlap check is
    made, and the default ``min_distance`` only removes solvent that is practically on top of
    a solute atom. It is much smaller than hydrogen bond distances (1.7 - 1.9 A) on purpose:
    a larger value deletes the waters that belong next to polar groups and leaves the droplet
    under-dense. Follow with energy minimization and equilibration.

    Args:
        modeller: Modeller to add the solvent to (modified in place)
        radius: radius of the sphere in angstrom
        center: center of the sphere in angstrom, defaults to the mean position of the atoms
            already in the Modeller
        solvent: name of a packaged solvent or path to a solvent box PDB
        min_distance: minimum distance in angstrom between solvent atoms and solute atoms

    Returns:
        number of solvent molecules added
    """
    _require_openmm()
    pdb = openmm.app.PDBFile(solvent_path(solvent))
    box = pdb.topology.getPeriodicBoxVectors()
    if box is None:
        raise ConfigurationError("Solvent box PDB needs a CRYST1 record")
    cell = np.array(box.value_in_unit(openmm.unit.angstrom), dtype=float)
    if np.abs(cell - np.diag(np.diag(cell))).max() > 1e-6:
        raise ConfigurationError("Only orthorhombic solvent boxes are supported")
    length = np.diag(cell)

    solute = _angstrom(modeller.positions)
    if center is None:
        if len(solute) == 0:
            raise ConfigurationError("Need a center if the Modeller has no atoms")
        center_xyz = solute.mean(axis=0)
    else:
        center_xyz = np.asarray(center, dtype=float)

    # wrap molecules (not atoms) into the box so periodic images fit together
    sol_xyz = _angstrom(pdb.positions)
    sol_atoms = _residue_atoms(pdb.topology)
    sol_centers = _residue_centers(pdb.topology, sol_xyz)
    wrap = -np.floor(sol_centers / length) * length
    for ires, atoms in enumerate(sol_atoms):
        sol_xyz[atoms] += wrap[ires]
    sol_centers += wrap

    lo = np.floor((center_xyz - radius) / length).astype(int)
    hi = np.floor((center_xyz + radius) / length).astype(int)
    nadded = 0
    for ix in range(lo[0], hi[0] + 1):
        for iy in range(lo[1], hi[1] + 1):
            for iz in range(lo[2], hi[2] + 1):
                shift = np.array([ix, iy, iz]) * length
                dist = np.linalg.norm(sol_centers + shift - center_xyz, axis=1)
                keep = []
                for ires in np.nonzero(dist <= radius)[0]:
                    if len(solute) > 0:
                        dmin = np.linalg.norm(sol_xyz[sol_atoms[ires]][:, None, :] + shift -
                                              solute[None, :, :],
                                              axis=2).min()
                        if dmin < min_distance:
                            continue
                    keep.append(int(ires))
                if not keep:
                    continue

                sub = openmm.app.Modeller(pdb.topology, pdb.positions)
                sub.delete([r for i, r in enumerate(sub.topology.residues()) if i not in keep])
                kept_atoms = [a for i in keep for a in sol_atoms[i]]
                new_xyz = (sol_xyz[kept_atoms] + shift) * 0.1 * openmm.unit.nanometer
                modeller.add(sub.topology, new_xyz)
                nadded += len(keep)
    return nadded


def select_shell(modeller: Any,
                 center: Sequence[float],
                 inner_radius: float,
                 first_residue: int = 0) -> list[int]:
    """Indices of all atoms in molecules whose center is farther than ``inner_radius`` from
    ``center``

    Args:
        modeller: Modeller (or anything with ``topology`` and ``positions``)
        center: center of the droplet in angstrom
        inner_radius: inner radius of the shell in angstrom
        first_residue: skip residues before this one (e.g. the solute)
    """
    _require_openmm()
    xyz = _angstrom(modeller.positions)
    centers = _residue_centers(modeller.topology, xyz)
    dist = np.linalg.norm(centers - np.asarray(center, dtype=float), axis=1)
    atoms = _residue_atoms(modeller.topology)
    return [
        a for ires, group in enumerate(atoms)
        if ires >= first_residue and dist[ires] > inner_radius for a in group
    ]


def add_position_restraints(system: Any,
                            positions: Any,
                            atoms: Sequence[int],
                            k: float = 5000.0) -> Any:
    """Tether atoms to their positions with harmonic restraints

    The energy is ``0.5 * k * |r - r0|^2`` for each restrained atom, where ``r0`` is its
    position in ``positions``. Restraints act only through OpenMM, so they should be
    applied to MM atoms.

    Args:
        system: OpenMM System (modified in place)
        positions: OpenMM positions (with units) holding the reference positions
        atoms: indices of the atoms to restrain
        k: force constant in kJ/mol/nm^2

    Returns:
        the force that was added to the system
    """
    _require_openmm()
    xyz = _angstrom(positions) * 0.1  # nm
    force = openmm.CustomExternalForce("0.5*k*((x-x0)^2+(y-y0)^2+(z-z0)^2)")
    force.addGlobalParameter("k", k)
    for name in ["x0", "y0", "z0"]:
        force.addPerParticleParameter(name)
    for i in atoms:
        force.addParticle(int(i), [float(x) for x in xyz[i]])
    system.addForce(force)
    return force
