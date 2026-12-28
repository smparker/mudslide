# -*- coding: utf-8 -*-
""" OpenMM interface for mudslide """

from __future__ import annotations

import copy as cp
from typing import Any

import numpy as np
from numpy.typing import ArrayLike

from ..exceptions import ConfigurationError
from .electronics import ElectronicModel_
from ..constants import bohr_to_angstrom, amu_to_au, Hartree_to_kJmol
from ..periodic_table import masses

try:
    # Suppress OpenMM warnings
    import warnings
    warnings.filterwarnings("ignore", message=".*SwigPyPacked.*")
    warnings.filterwarnings("ignore", message=".*SwigPyObject.*")
    warnings.filterwarnings("ignore", message=".*swigvarlink.*")
    import openmm
    import openmm.app
    OPENMM_INSTALLED = True
except ImportError:
    OPENMM_INSTALLED = False


def openmm_is_installed() -> bool:
    """Check if OpenMM is installed"""
    return OPENMM_INSTALLED


class OpenMM(ElectronicModel_):
    """OpenMM interface"""

    def __init__(self,
                 pdb: Any,
                 ff: Any,
                 system: Any,
                 platform_name: str = "Reference",
                 properties: dict | None = None) -> None:
        """Initialize OpenMM interface"""
        super().__init__(representation="adiabatic",
                         nstates=1,
                         nparticles=pdb.topology.getNumAtoms(),
                         ndims=3)

        self._pdb = pdb
        self._ff = ff
        self._system = system

        # check if there are constraints
        num_constraints = self._system.getNumConstraints()
        if num_constraints > 0:
            raise ConfigurationError(
                "OpenMM system has constraints, which are not supported by mudslide. "
                +
                "Please remove constraints from the system and use the rigidWater=True option."
            )

        # check if there are virtual sites
        if any(
                self._system.isVirtualSite(i)
                for i in range(self._system.getNumParticles())):
            raise ConfigurationError(
                "OpenMM system has virtual sites, which are not supported by mudslide."
            )

        # get charges
        try:
            nonbonded = [
                f for f in self._system.getForces()
                if isinstance(f, openmm.NonbondedForce)
            ][0]
            self._charges = np.array([
                nonbonded.getParticleParameters(i)[0].value_in_unit(
                    openmm.unit.elementary_charge)
                for i in range(self.nparticles)
            ])
        except IndexError as exc:
            raise ConfigurationError(
                "Can't find charges from OpenMM,"
                " probably because mudslide only understands Amber-like forces"
            ) from exc

        self._platform_name = platform_name
        self._properties = properties if properties is not None else {}
        self._build_simulation()

        xyz = np.array(self._convert_openmm_position_to_au(
            pdb.getPositions())).reshape(-1)
        self._position = xyz
        self.atom_types = [
            atom.element.symbol.lower() for atom in self._pdb.topology.atoms()
        ]
        self.mass = np.array(
            [masses[e] for e in self.atom_types for i in range(3)])
        self.mass *= amu_to_au
        self.energies = np.zeros([1], dtype=np.float64)

    def _build_simulation(self) -> None:
        """Create the integrator and simulation (and context) for the current system"""
        # make dummy integrator
        self._integrator = openmm.VerletIntegrator(0.001 *
                                                   openmm.unit.picoseconds)

        # create simulation
        platform = openmm.Platform.getPlatformByName(self._platform_name)
        self._simulation = openmm.app.Simulation(self._pdb.topology,
                                                 self._system, self._integrator,
                                                 platform, self._properties)

    def clone(self) -> OpenMM:
        """Return a copy that owns its own system and context

        OpenMM objects can't be copied with copy.deepcopy, but a System can be rebuilt
        through its XML serialization, and the simulation only depends on the system, the
        topology, and the platform. The (read-only) pdb and force field are shared.
        """
        out = cp.copy(self)
        out._system = openmm.XmlSerializer.deserialize(
            openmm.XmlSerializer.serialize(self._system))
        out._build_simulation()
        for key, val in vars(out).items():
            if isinstance(val, np.ndarray):
                setattr(out, key, np.copy(val))
        return out

    def __deepcopy__(self, memo: Any) -> OpenMM:
        memo[id(self)] = out = self.clone()
        return out

    def _convert_au_position_to_openmm(self, xyz: np.ndarray) -> Any:
        """Convert position from bohr to nanometer using OpenMM units"""
        nm = openmm.unit.nanometer
        return (xyz.reshape(-1, 3) * bohr_to_angstrom * 0.1) * nm

    def _convert_openmm_position_to_au(self, xyz: Any) -> np.ndarray:
        """Convert position from nanometer to bohr using OpenMM units"""
        nm = openmm.unit.nanometer
        return np.array(xyz / nm).reshape(-1) * (10.0 / bohr_to_angstrom)

    def _convert_openmm_force_to_au(self, force: Any) -> np.ndarray:
        kjmol = openmm.unit.kilojoules_per_mole
        nm = openmm.unit.nanometer
        return np.array(force * nm / kjmol).reshape(
            1, -1) / Hartree_to_kJmol * 0.1 * bohr_to_angstrom

    def _convert_energy_to_au(self, energy: Any) -> float:
        kjmol = openmm.unit.kilojoules_per_mole
        return energy / kjmol / Hartree_to_kJmol

    def compute(self,
                X: np.ndarray,
                couplings: Any = None,
                gradients: Any = None,
                reference: Any = None) -> None:
        """Compute energy and forces"""
        self._position = X
        xyz = self._convert_au_position_to_openmm(X)

        self._simulation.context.setPositions(xyz)
        state = self._simulation.context.getState(getPositions=True,
                                                  getEnergy=True,
                                                  getForces=True)

        self.energies = np.array(
            [self._convert_energy_to_au(state.getPotentialEnergy())])
        self._hamiltonian = np.zeros([1, 1])
        self._hamiltonian[0, 0] = self.energies[0]

        self._force = self._convert_openmm_force_to_au(
            state.getForces(asNumpy=True))
        self._forces_available[:] = True
