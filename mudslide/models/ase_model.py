# -*- coding: utf-8 -*-
"""Generic wrapper for any ASE calculator (including machine learned potentials)"""

from __future__ import annotations

import copy as cp
from typing import Any

import numpy as np

from ..constants import amu_to_au, angstrom_to_bohr, bohr_to_angstrom, eVtoHartree
from ..exceptions import ConfigurationError
from .electronics import ElectronicModel_

try:
    import ase
    ASE_INSTALLED = True
except ImportError:
    ASE_INSTALLED = False


def ase_is_installed() -> bool:
    """Check if ASE is installed"""
    return ASE_INSTALLED


class ASEModel(ElectronicModel_):
    """Ground state model that gets energies and forces from an ASE calculator

    Anything that can be attached to an ``ase.Atoms`` object as a calculator can be used:
    ASE's own calculators, and packages that provide ASE interfaces, such as the machine
    learned potentials UMA (``fairchem``) and AIMNet2 (``aimnet``). Only the ground state
    is available, so this model is for adiabatic dynamics.

    ASE is not a requirement of mudslide and is only imported when this model is used.

    Parameters
    ----------
    atoms : ase.Atoms
        System, with a calculator attached or passed through ``calculator``. The positions
        in ``atoms`` are the initial positions. The cell, periodic boundary conditions, and
        any ``atoms.info`` entries (such as charge and spin for UMA) are used as given.
        Masses are taken from ``atoms`` (see ``Atoms.set_masses``).
    calculator : ase.calculators.calculator.Calculator, optional
        Calculator to use. Defaults to ``atoms.calc``.

    Notes
    -----
    Positions are in bohr and energies and forces in Hartree and Hartree/bohr, as for all
    mudslide models. Conversions to ASE's Angstrom and eV happen here.

    A clone shares the calculator, which is usually what is wanted for machine learned
    potentials that carry large models, but calculators that keep state on disk
    should not be used in parallel.
    """

    def __init__(self, atoms: Any, calculator: Any = None) -> None:
        if not ASE_INSTALLED:
            raise ConfigurationError("ASEModel requires ASE (pip install ase)")

        calc = calculator if calculator is not None else atoms.calc
        if calc is None:
            raise ConfigurationError("ASEModel needs a calculator, either attached to the "
                                     "atoms or given with calculator=")

        super().__init__(representation="adiabatic",
                         nstates=1,
                         nparticles=len(atoms),
                         ndims=3,
                         atom_types=[s.lower() for s in atoms.get_chemical_symbols()])

        self._atoms = atoms.copy()
        self._atoms.info = cp.deepcopy(atoms.info)
        self._atoms.calc = calc

        self._position = self._atoms.get_positions().reshape(-1) * angstrom_to_bohr
        self.mass = np.repeat(self._atoms.get_masses(), 3) * amu_to_au
        self.energies = np.zeros([1], dtype=np.float64)

    @property
    def atoms(self) -> Any:
        """The ASE Atoms object used for the calculations (at the last computed position)"""
        return self._atoms

    def compute(self,
                X: np.ndarray,
                couplings: Any = None,
                gradients: Any = None,
                reference: Any = None) -> None:
        """Compute energy and forces"""
        self._position = X
        self._atoms.set_positions(np.asarray(X).reshape(-1, 3) * bohr_to_angstrom)

        energy = self._atoms.get_potential_energy() / eVtoHartree
        forces = self._atoms.get_forces() * (bohr_to_angstrom / eVtoHartree)

        self.energies = np.array([energy])
        self._hamiltonian = np.array([[energy]])
        self._force = forces.reshape(1, -1)
        self._forces_available[:] = True

    def clone(self) -> ASEModel:
        """Return a copy with its own Atoms object, sharing the calculator"""
        out = cp.copy(self)
        out._atoms = self._atoms.copy()
        out._atoms.info = cp.deepcopy(self._atoms.info)
        out._atoms.calc = self._atoms.calc
        for key, val in vars(out).items():
            if isinstance(val, np.ndarray):
                setattr(out, key, np.copy(val))
        return out

    def __deepcopy__(self, memo: Any) -> ASEModel:
        memo[id(self)] = out = self.clone()
        return out
