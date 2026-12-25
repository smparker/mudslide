# -*- coding: utf-8 -*-
"""QM/MM model using turbomole and OpenMM"""

from __future__ import annotations

import copy as cp
from typing import Any

import numpy as np

try:
    import openmm
    import openmm.app
    OPENMM_INSTALLED = True
except ImportError:
    OPENMM_INSTALLED = False

from ..exceptions import ConfigurationError
from .electronics import ElectronicModel_


class QMMM(ElectronicModel_):
    """A QM/MM model"""

    def __init__(self, qm_model: ElectronicModel_,
                 mm_model: ElectronicModel_) -> None:
        self._qm_model = qm_model
        self._mm_model = mm_model

        # initialize position with mm_model
        self._position = np.copy(mm_model._position)

        self._ndof_qm = qm_model.ndof
        self._qm_atoms = list(range(self._ndof_qm // 3))
        self._nqm = len(self._qm_atoms)

        # update position for qm atoms, just in case they are different
        self._position[:self._ndof_qm] = qm_model._position

        super().__init__(nstates=qm_model.nstates,
                         nparticles=mm_model.nparticles,
                         ndims=3,
                         atom_types=mm_model.atom_types)
        self.mass = np.copy(mm_model.mass)

        if not self.check_qm_and_mm_regions(self._qm_atoms):
            raise ConfigurationError(
                "QM atoms must have the same elements in the QM and MM models.")
        self.remove_qm_interactions(self._qm_atoms)

        # excited states need the nonadiabatic couplings on the MM point charges as well
        if self.nstates > 1:
            self._qm_model.control.add_pcnac()  # type: ignore[attr-defined]

    def check_qm_and_mm_regions(self, qm_atoms: list[int]) -> bool:
        """Check to make sure that the atoms labelled QM
        have at least the same elements listed in the QM model
        and the MM model.
        """
        qm_elements = self._qm_model.atom_types
        assert self._mm_model.atom_types is not None
        qm_elements_in_mm = [self._mm_model.atom_types[i] for i in qm_atoms]
        return qm_elements == qm_elements_in_mm

    def remove_qm_interactions(self, qm_atoms: list[int]) -> None:
        """Remove bonded interactions of QM atoms from the MM model

        Args:
            indices (list): list of indices of QM atoms
        """
        num_bond_removed = 0
        num_angl_removed = 0
        num_tors_removed = 0
        for force in self._mm_model._system.getForces():  # type: ignore[attr-defined]
            if isinstance(force, openmm.HarmonicBondForce):
                for n in range(force.getNumBonds()):
                    a, b, r, k = force.getBondParameters(n)
                    if a in qm_atoms and b in qm_atoms:
                        force.setBondParameters(n, a, b, r, k * 0.000)
                        num_bond_removed += 1
                    if (a in qm_atoms) != (b in qm_atoms):
                        raise ConfigurationError(
                            "Bonded interactions between QM and MM regions not allowed."
                            f"Atoms {a:d} and {b:d} are bonded across regions.")
            elif isinstance(force, openmm.HarmonicAngleForce):
                for n in range(force.getNumAngles()):
                    a, b, c, t, k = force.getAngleParameters(n)
                    in_qm = [x in qm_atoms for x in [a, b, c]]
                    if all(in_qm):
                        force.setAngleParameters(n, a, b, c, t, k * 0.000)
                        num_angl_removed += 1
                    elif any(in_qm):
                        raise ConfigurationError(
                            "Bonded interactions between QM and MM regions not allowed."
                            f"Atoms {a:d}, {b:d}, and {c:d} are bonded across regions."
                        )
            elif isinstance(force, openmm.PeriodicTorsionForce):
                for n in range(force.getNumTorsions()):
                    a, b, c, d, mult, phi, k = force.getTorsionParameters(n)
                    in_qm = [x in qm_atoms for x in [a, b, c, d]]
                    if all(in_qm):
                        force.setTorsionParameters(n, a, b, c, d, mult, phi,
                                                   k * 0.000)
                        num_tors_removed += 1
                    elif any(in_qm):
                        raise ConfigurationError(
                            "Bonded interactions between QM and MM regions not allowed."
                            f"Atoms {a:d}, {b:d}, {c:d}, and {d:d} are bonded across regions."
                        )
            elif isinstance(force, openmm.NonbondedForce):
                for n in range(force.getNumParticles()):
                    chg, sig, eps = force.getParticleParameters(n)
                    if n in qm_atoms:
                        force.setParticleParameters(n, chg * 0, sig, eps)

                # add exceptions for qm-qm nonbonded interactions
                for i in qm_atoms:
                    for j in range(i):
                        force.addException(i, j, 0, 1, 0, replace=True)
            elif isinstance(force, openmm.CustomExternalForce):
                # position restraints (see mudslide.solvate) are fine on MM atoms
                for n in range(force.getNumParticles()):
                    idx = force.getParticleParameters(n)[0]
                    if idx in qm_atoms:
                        raise ConfigurationError(
                            f"QM atom {idx:d} cannot have an external force in the MM model.")
            elif isinstance(force, openmm.CMMotionRemover):
                raise ConfigurationError(
                    "Cannot use CMMotionRemover in QM/MM model. Turn it off by setting removeCMMotion=False when preparing the System()."
                )
            else:
                raise ConfigurationError(
                    f"Force {force.__class__.__name__} not supported in QM/MM model."
                )

        # An OpenMM Context copies the System when it is created, so the changes above only
        # take effect in a new Context.
        self._mm_model._build_simulation()  # type: ignore[attr-defined]

    def compute(self,
                X: np.ndarray,
                couplings: Any = None,
                gradients: Any = None,
                reference: Any = None) -> None:
        """Computes QM/MM energy by calling OpenMM and Turbomole and stitching together the results"""
        self._position = X
        qmxyz = X[:self._ndof_qm]

        self._mm_model.compute(X)

        only_mm_xyz = X[self._ndof_qm:]
        only_mm_charges = self._mm_model._charges[self._nqm:]  # type: ignore[attr-defined]
        self._qm_model.control.add_point_charges(  # type: ignore[attr-defined]
            only_mm_xyz.reshape(-1, 3), only_mm_charges)
        self._qm_model.compute(qmxyz,
                               couplings=couplings,
                               gradients=gradients,
                               reference=reference)

        # the MM model has a single "state", so its energy is a constant shift
        self._hamiltonian = (self._qm_model.hamiltonian +
                             self._mm_model.hamiltonian[0, 0] * np.eye(self.nstates))
        self.energies = np.diag(self._hamiltonian).copy()

        self._stitch()

    def _stitch(self) -> None:
        """Combine forces and couplings from the QM model, the QM point charge data, and MM

        Forces on QM atoms come from the QM model, and forces on MM atoms are the MM force
        plus the (state dependent) force of the QM density on the point charges. Derivative
        couplings are zero except on the QM atoms and the point charges.
        """
        qm: Any = self._qm_model
        nqm = self._ndof_qm

        self._force = np.zeros([self.nstates, self.ndof])
        self._force[:, :] = self._mm_model._force
        self._force[:, :nqm] += qm._force
        self._forces_available = np.copy(qm._forces_available)
        if qm._pc_force is not None:
            self._force[:, nqm:] += qm._pc_force
            self._forces_available &= qm._pc_forces_available
        else:
            self._forces_available[:] = False

        self._derivative_coupling = np.zeros([self.nstates, self.nstates, self.ndof])
        self._derivative_couplings_available = np.eye(self.nstates, dtype=bool)
        if self.nstates > 1 and hasattr(qm, "_derivative_coupling"):
            self._derivative_coupling[:, :, :nqm] = qm._derivative_coupling
            available = np.copy(qm._derivative_couplings_available)
            if qm._pc_derivative_coupling is not None:
                self._derivative_coupling[:, :, nqm:] = qm._pc_derivative_coupling
                available &= qm._pc_derivative_couplings_available | np.eye(self.nstates,
                                                                          dtype=bool)
            else:
                available[:] = np.eye(self.nstates, dtype=bool)
            self._derivative_couplings_available = available

    def compute_additional(self, couplings: Any = None, gradients: Any = None) -> None:
        """Compute missing gradients/couplings at the current geometry

        The QM model does the work (it knows which Turbomole modules to rerun) and the
        results are stitched together with the MM data again.
        """
        needed_g = self._needed_gradients(gradients)
        needed_c = self._needed_couplings(couplings)
        if not needed_g and not needed_c:
            return

        self._qm_model.compute_additional(couplings=needed_c, gradients=needed_g)
        self._stitch()

        still_g = self._needed_gradients(needed_g)
        still_c = self._needed_couplings(needed_c)
        if still_g or still_c:
            raise ConfigurationError(
                f"QM/MM could not compute gradients={still_g}, couplings={still_c}")

    def clone(self) -> QMMM:
        """Return a copy of the QMMM object that owns its own QM and MM resources

        The submodels are cloned (a new Turbomole work directory and a new OpenMM context)
        rather than rebuilding through __init__, because the MM system has already had the
        QM interactions removed.
        """
        out = cp.copy(self)
        out._qm_model = self._qm_model.clone()
        out._mm_model = self._mm_model.clone()
        for key, val in vars(out).items():
            if isinstance(val, np.ndarray):
                setattr(out, key, np.copy(val))
        return out
