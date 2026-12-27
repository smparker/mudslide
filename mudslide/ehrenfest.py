# -*- coding: utf-8 -*-
"""Propagating Ehrenfest trajectories"""

from __future__ import annotations

from typing import Any, Dict, TYPE_CHECKING

import numpy as np

from .math import poisson_prob_scale
from .propagator import Propagator_
from .surface_hopping_md import SurfaceHoppingMD
from .surface_hopping_propagator import SHPropagator, SHVVPropagator
from .trajectory_md import TrajectoryMD

if TYPE_CHECKING:
    from .models.electronics import ElectronicModel_


class EhrenfestVVPropagator(SHVVPropagator):
    """Velocity Verlet propagator for Ehrenfest dynamics.

    The Ehrenfest force depends on coherences, which can oscillate faster than the nuclei
    move. For example, a gap of 0.3 Hartree has a period of 21 atomic units, similar to a
    common time step. The velocity is therefore updated with the average of the density
    matrix over the time step, instead of its value at the start.
    """

    def __call__(self, traj: 'Ehrenfest', nsteps: int) -> None:
        """Propagate trajectory using Velocity Verlet algorithm.

        Parameters
        ----------
        traj : Ehrenfest
            Trajectory object to propagate
        nsteps : int
            Number of steps to propagate
        """
        dt = traj.dt
        for _ in range(nsteps):
            acceleration = traj.force(traj.electronics) / traj.mass
            traj.last_position = traj.position
            traj.position += traj.velocity * dt + 0.5 * acceleration * dt * dt

            traj.last_electronics, traj.electronics = traj.electronics, traj.model.update(
                traj.position,
                electronics=traj.electronics,
                gradients=traj.needed_gradients(),
                couplings=traj.needed_couplings())
            assert traj.last_electronics is not None
            assert traj.electronics is not None

            def step_force(rho: np.ndarray) -> np.ndarray:
                """average of the forces at the start and the end of the step"""
                return 0.5 * (traj.force(traj.last_electronics, rho) +
                              traj.force(traj.electronics, rho))

            # estimate the velocity to compute couplings, then use it to average the density
            last_velocity = traj.velocity.copy()
            traj.last_velocity = last_velocity
            traj.velocity = last_velocity + step_force(traj.rho) / traj.mass * dt
            average_rho = traj.average_density_matrix(traj.last_electronics,
                                                      traj.electronics)

            traj.propagate_electronics(traj.last_electronics, traj.electronics,
                                       dt)
            traj.velocity = last_velocity + step_force(average_rho) / traj.mass * dt

            traj.time += dt
            traj.nsteps += 1


class Ehrenfest(SurfaceHoppingMD):
    """Ehrenfest dynamics.

    This class implements Ehrenfest dynamics, where the electronic degrees of freedom
    are treated quantum mechanically and the nuclear degrees of freedom are treated
    classically. The force on the nuclei is computed as the expectation value of the
    force operator over the electronic density matrix.

    Surface hopping options (hopping_probability, hopping_method, forced_hop_threshold,
    zeta_list) are not used in Ehrenfest dynamics.
    """
    recognized_options = TrajectoryMD.recognized_options + [
        "electronic_integration", "max_electronic_dt",
        "starting_electronic_intervals", "state0"
    ]

    def __init__(self, *args: Any, **kwargs: Any):
        """Initialize Ehrenfest dynamics.

        Parameters
        ----------
        *args : Any
            Positional arguments passed to SurfaceHoppingMD
        **kwargs : Any
            Keyword arguments passed to SurfaceHoppingMD
        """
        kwargs.setdefault("outcome_type", "populations")
        SurfaceHoppingMD.__init__(self, *args, **kwargs)

    def make_propagator(self, model: ElectronicModel_,
                        options: Dict[str, Any]) -> Propagator_:
        """Create the Ehrenfest propagator.

        Parameters
        ----------
        model : ElectronicModel
            Model object defining problem.
        options : Dict[str, Any]
            Options dictionary.

        Returns
        -------
        Propagator_
            Ehrenfest propagator instance.
        """
        SHPropagator(model, options.get("propagator", "vv"))  # checks the options
        return EhrenfestVVPropagator()

    def needed_gradients(self) -> list[int] | None:
        """Ehrenfest needs all forces since it sums over all states.

        Returns
        -------
        None
            None means all state gradients are needed.
        """
        return None

    def potential_energy(self,
                         electronics: ElectronicModel_ | None = None) -> float:
        """Calculate Ehrenfest potential energy.

        The potential energy is computed as the trace of the product of the
        density matrix and the Hamiltonian.

        Parameters
        ----------
        electronics : ElectronicModel, optional
            ElectronicStates from current step, by default None

        Returns
        -------
        np.floating
            Potential energy
        """
        if electronics is None:
            electronics = self.electronics
        assert electronics is not None
        return np.real(np.trace(np.dot(self.rho, electronics.hamiltonian)))

    def force(self,
              electronics: ElectronicModel_ | None = None,
              rho: np.ndarray | None = None) -> np.ndarray:
        r"""Calculate Ehrenfest force.

        The force is computed as the trace of the product of the density matrix
        and the force operator, :math:`\sum_{ij} \rho_{ji} F_{ij}`. Energy is not conserved
        without the off-diagonal elements.

        Parameters
        ----------
        electronics : ElectronicModel, optional
            ElectronicStates from current step, by default None
        rho : np.ndarray, optional
            Density matrix, by default the current one

        Returns
        -------
        np.ndarray
            Force vector
        """
        if electronics is None:
            electronics = self.electronics
        assert electronics is not None
        if rho is None:
            rho = self.rho

        return np.real(np.einsum("ji,ijx->x", rho, electronics.force_matrix))

    def average_density_matrix(self, last_electronics: ElectronicModel_,
                               this_electronics: ElectronicModel_) -> np.ndarray:
        r"""Average the density matrix over the next time step.

        This computes :math:`\frac{1}{\Delta t} \int_0^{\Delta t} e^{-iHt} \rho e^{iHt} dt`,
        in which :math:`H` is constant, like in the propagation of the density matrix. Must be
        called before the density matrix is propagated.

        Parameters
        ----------
        last_electronics : ElectronicModel
            Electronic states from previous step
        this_electronics : ElectronicModel
            Electronic states from current step

        Returns
        -------
        np.ndarray
            Averaged density matrix
        """
        H = self.hamiltonian_propagator(last_electronics, this_electronics)
        eps, co = np.linalg.eigh(H)
        rho = co.conj().T @ self.rho @ co
        rho *= poisson_prob_scale(1j * self.dt * np.subtract.outer(eps, eps))
        return co @ rho @ co.conj().T

    def surface_hopping(self, last_electronics: ElectronicModel_,
                        this_electronics: ElectronicModel_) -> None:
        """Handle surface hopping.

        In Ehrenfest dynamics, surface hopping is not performed as the electronic
        states are treated quantum mechanically.

        Parameters
        ----------
        last_electronics : ElectronicModel
            Electronic states from previous step
        this_electronics : ElectronicModel
            Electronic states from current step
        """
        return
