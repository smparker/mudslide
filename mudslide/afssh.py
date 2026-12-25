# -*- coding: utf-8 -*-
"""Propagating Augmented-FSSH (A-FSSH) trajectories."""

from __future__ import annotations

import warnings
from typing import Any, Dict, TYPE_CHECKING

import numpy as np

from .exceptions import ComputeError, ConfigurationError
from .util import is_string
from .math import poisson_prob_scale
from .propagation import rk4
from .surface_hopping_md import SurfaceHoppingMD
from .propagator import Propagator_

if TYPE_CHECKING:
    from .models.electronics import ElectronicModel_
    from .surface_hopping_propagator import SHPropagator


IMAGINARY_NORM_TOLERANCE: float = 1e-10
ZERO_DIVISION_FLOOR: float = 1e-10

#: Settings that make up each published version of A-FSSH.
AFSSH_VERSIONS: dict[str, dict[str, str]] = {
    "2011": {
        "augmented_moments": "matrix",
        "collapse_rule": "2011",
        "moments_after_hop": "shift",
        "rescale_direction": "delP"
    },
    "2012": {
        "augmented_moments": "matrix",
        "collapse_rule": "2012",
        "moments_after_hop": "zero",
        "rescale_direction": "coupling"
    },
    "2016": {
        "augmented_moments": "diagonal",
        "collapse_rule": "2016",
        "moments_after_hop": "zero",
        "rescale_direction": "coupling"
    },
}

#: Allowed values for each setting.
AFSSH_SETTINGS: dict[str, list[str]] = {
    "augmented_moments": ["matrix", "diagonal"],
    "collapse_rule": ["2011", "2012", "2016"],
    "moments_after_hop": ["shift", "zero"],
    "rescale_direction": ["delP", "coupling"],
}


class AFSSHVVPropagator(Propagator_):
    """Surface Hopping Velocity Verlet propagator."""

    def __init__(self, **options: Any) -> None:
        """Initialize the propagator.

        Parameters
        ----------
        **options : Any
            Option dictionary for configuration.
        """
        super().__init__()

    def __call__(self, traj: 'AugmentedFSSH', nsteps: int) -> None:  # type: ignore[override]
        """Propagate trajectory using Surface Hopping Velocity Verlet algorithm.

        Parameters
        ----------
        traj : AugmentedFSSH
            Trajectory object to propagate.
        nsteps : int
            Number of steps to propagate.
        """
        dt = traj.dt
        # first update nuclear coordinates
        for _ in range(nsteps):
            # Advance position using Velocity Verlet
            acceleration = traj.force(traj.electronics) / traj.mass
            traj.last_position = traj.position
            traj.position += traj.velocity * dt + 0.5 * acceleration * dt * dt

            # calculate electronics at new position
            traj.last_electronics, traj.electronics = traj.electronics, traj.model.update(
                traj.position,
                electronics=traj.electronics,
                gradients=traj.needed_gradients(),
                couplings=traj.needed_couplings())

            # Update velocity using Velocity Verlet
            last_acceleration = traj.force(traj.last_electronics) / traj.mass
            this_acceleration = traj.force(traj.electronics) / traj.mass
            traj.last_velocity = traj.velocity.copy()  # velocity is updated in place
            traj.velocity += 0.5 * (last_acceleration + this_acceleration) * dt

            assert traj.last_electronics is not None
            assert traj.electronics is not None
            # moments depend on the density matrix from before it is propagated
            traj.advance_moments(traj.last_electronics, traj.electronics)

            # now propagate the electronic wavefunction to the new time
            traj.propagate_electronics(traj.last_electronics, traj.electronics,
                                       dt)
            traj.surface_hopping(traj.last_electronics, traj.electronics)

            traj.time += dt
            traj.nsteps += 1


class AFSSHPropagator(Propagator_):  # pylint: disable=abstract-method
    """Surface Hopping propagator factory.

    This class serves as a factory for creating different types of propagators
    used in adiabatic FSSH molecular dynamics simulations.
    """

    def __new__(cls, model: ElectronicModel_, prop_options: Any = "vv") -> Propagator_:  # type: ignore[misc]
        """Create a new surface hopping propagator instance.

        Parameters
        ----------
        model : Any
            Model object defining the problem.
        prop_options : Any, optional
            Propagator options, can be a string or dictionary, by default "vv".

        Returns
        -------
        SHPropagator
            A new propagator instance.

        Raises
        ------
        ValueError
            If the propagator type is unknown.
        Exception
            If prop_options is not a string or dictionary.
        """
        if is_string(prop_options):
            prop_options = {"type": prop_options}
        elif not isinstance(prop_options, dict):
            raise ConfigurationError("prop_options must be a string or a dictionary")

        proptype = prop_options.get("type", "vv")
        if proptype.lower() == "vv":
            return AFSSHVVPropagator(**prop_options)
        raise ConfigurationError(
            f"Unrecognized surface hopping propagator type: {proptype}.")


class AugmentedFSSH(SurfaceHoppingMD):
    """Augmented-FSSH (A-FSSH) dynamics, by Subotnik and coworkers.

    Several versions of A-FSSH have been published. The ``afssh_version`` option selects one:

    - ``"2011"``: Subotnik, Shenvi JCP 134, 024105 (2011); doi: 10.1063/1.3506779.
      Only for two electronic states.
    - ``"2012"``: Landry, Subotnik JCP 137, 22A513 (2012); doi: 10.1063/1.4733675, and
      erratum JCP 137, 229901 (2012).
    - ``"2016"`` (default): Jain, Alguire, Subotnik JCTC 12, 5256 (2016);
      doi: 10.1021/acs.jctc.6b00673. The only version that does not need off-diagonal
      elements of the force matrix.

    The versions differ in four settings, which can be overridden one at a time:

    ===================== ========== ============ ============
    option                2011       2012         2016
    ===================== ========== ============ ============
    ``augmented_moments`` "matrix"   "matrix"     "diagonal"
    ``collapse_rule``     "2011"     "2012"       "2016"
    ``moments_after_hop`` "shift"    "zero"       "zero"
    ``rescale_direction`` "delP"     "coupling"   "coupling"
    ===================== ========== ============ ============

    The moments are always relative to those of the active state.

    None of the versions reverse the velocity after frustrated hops by default. This is
    controlled by the ``velocity_reversal`` option of SurfaceHoppingMD.
    """

    recognized_options = SurfaceHoppingMD.recognized_options + [
        "augmented_integration", "afssh_version"
    ] + list(AFSSH_SETTINGS)

    def __init__(self, *args: Any, **options: Any):
        """Initialize an A-FSSH trajectory.

        Parameters
        ----------
        *args : Any
            Positional arguments of SurfaceHoppingMD.
        **options : Any
            Options of SurfaceHoppingMD, and the following:

        Other Parameters
        ----------------
        afssh_version : str, optional
            Published version to follow: "2011", "2012", or "2016". Default is "2016".
        augmented_moments : str, optional
            Whether to propagate the full "matrix" of moments, or an approximation that
            keeps only its "diagonal". Default depends on afssh_version.
        collapse_rule : str, optional
            Collapse and reset rates: "2011", "2012", or "2016". See `gamma_collapse`.
            Default depends on afssh_version.
        moments_after_hop : str, optional
            After a hop, "shift" the moments to be relative to the new active state, or set
            them to "zero". Default depends on afssh_version.
        rescale_direction : str, optional
            Rescale momentum along the difference of "delP", or along the derivative
            "coupling". Default depends on afssh_version.
        augmented_integration : str, optional
            Method to integrate the "matrix" moments: "exp" or "rk4". Default is
            electronic_integration.
        """
        options[
            'hopping_method'] = 'instantaneous'  # force instantaneous hopping
        SurfaceHoppingMD.__init__(self, *args, **options)

        self.augmented_integration = options.get(
            "augmented_integration", self.electronic_integration).lower()

        version = str(options.get("afssh_version", "2016"))
        if version not in AFSSH_VERSIONS:
            raise ConfigurationError(
                f"afssh_version should be one of {list(AFSSH_VERSIONS)}, not {version}")
        settings = dict(AFSSH_VERSIONS[version])
        for key, allowed in AFSSH_SETTINGS.items():
            settings[key] = str(options.get(key, settings[key]))
            if settings[key] not in allowed:
                raise ConfigurationError(
                    f"{key} should be one of {allowed}, not {settings[key]}")
        self.augmented_moments = settings["augmented_moments"]
        self.collapse_rule = settings["collapse_rule"]
        self.moments_after_hop = settings["moments_after_hop"]
        self.rescale_direction = settings["rescale_direction"]
        if self.collapse_rule == "2011" and self.model.nstates != 2:
            raise ConfigurationError(
                "The 2011 collapse rule is only defined for two electronic states")

        self.delR = np.zeros(
            [self.model.ndof, self.model.nstates, self.model.nstates],
            dtype=np.complex128)
        self.delP = np.zeros(
            [self.model.ndof, self.model.nstates, self.model.nstates],
            dtype=np.complex128)

        self.propagator: Propagator_ = AFSSHPropagator(self.model, "vv")  # type: ignore[assignment]

    def needed_gradients(self) -> list[int] | None:
        """A-FSSH needs all forces for force_matrix computation.

        Returns
        -------
        None
            None means all state gradients are needed.
        """
        return None

    def snapshot(self) -> Dict[str, Any]:
        """Collect data from run for logging, including the moments.

        Returns
        -------
        Dict[str, Any]
            Dictionary with all data from current time step. If augmented_moments is
            "diagonal", delR and delP only contain the diagonal, with shape (ndof, nstates).
        """
        out = super().snapshot()
        states = range(self.model.nstates)
        for name, moment in (("delR", self.delR), ("delP", self.delP)):
            if self.augmented_moments == "diagonal":
                out[name] = np.real(moment[:, states, states]).tolist()
            else:
                out[name] = np.ascontiguousarray(moment).view(
                    dtype=np.float64).tolist()
        return out

    def restore_snapshot(self, snap: Dict[str, Any]) -> None:
        """Restore the moments for a restart.

        Parameters
        ----------
        snap : Dict[str, Any]
            Last snapshot in the trajectory log.
        """
        super().restore_snapshot(snap)
        if "delR" not in snap or "delP" not in snap:
            warnings.warn(
                "Trajectory log does not contain A-FSSH moments, so they restart from zero.")
            return

        logged = "diagonal" if np.ndim(snap["delR"]) == 2 else "matrix"
        if logged != self.augmented_moments:
            warnings.warn(
                f"Trajectory log has {logged} A-FSSH moments, but restarting with "
                f"{self.augmented_moments} moments. Options such as afssh_version are not "
                "logged and must be passed to restart() again.")
        states = range(self.model.nstates)
        for name, moment in (("delR", self.delR), ("delP", self.delP)):
            if logged == "diagonal":
                moment[:, states, states] = snap[name]
            elif self.augmented_moments == "diagonal":
                moment[:, states, states] = np.real(snap[name][:, states, states])
            else:
                moment[:] = snap[name]

    def apply_state_signs(self, signs: np.ndarray) -> None:
        """Change the signs of electronic states in the density matrix and the moments.

        Parameters
        ----------
        signs : np.ndarray
            1 or -1 for each electronic state.
        """
        super().apply_state_signs(signs)
        self.delR *= np.outer(signs, signs)
        self.delP *= np.outer(signs, signs)

    def compute_delF(self, this_electronics: ElectronicModel_) -> np.ndarray:
        """Compute the difference in forces between states.

        Parameters
        ----------
        this_electronics : ElectronicModel
            Current electronic state information.

        Returns
        -------
        numpy.ndarray
            Matrix of force differences between states.
        """
        delF = np.copy(this_electronics.force_matrix)
        F0 = self.force(this_electronics)
        for i in range(self.model.nstates):
            delF[i, i, :] -= F0
        return delF

    def advance_moments(self, last_electronics: ElectronicModel_,
                        this_electronics: ElectronicModel_) -> None:
        """Propagate delR and delP over one time step.

        Must be called before the density matrix is propagated.

        Parameters
        ----------
        last_electronics : ElectronicModel
            Electronic state information from previous step.
        this_electronics : ElectronicModel
            Electronic state information from current step.
        """
        if self.augmented_moments == "matrix":
            last_delP = np.copy(self.delP)
            self.advance_delP(last_electronics, this_electronics)
            self.advance_delR(last_electronics, this_electronics, last_delP)
        else:
            self.advance_diagonal_moments(last_electronics, this_electronics)
        self.shift_moments()

    def shift_moments(self, state: int | None = None) -> None:
        """Make the moments relative to those of one state.

        This has no effect on the propagation, which only depends on differences.

        Parameters
        ----------
        state : int, optional
            State whose moments become zero. Default is the active state.
        """
        if state is None:
            state = self.state
        for moment in (self.delR, self.delP):
            active = moment[:, state, state].copy()
            for i in range(self.model.nstates):
                moment[:, i, i] -= active

    def advance_delR(self, last_electronics: ElectronicModel_,
                     this_electronics: ElectronicModel_,
                     last_delP: np.ndarray) -> None:
        """Propagate delR using Eq. (29) from Subotnik 2011 JCP.

        Parameters
        ----------
        last_electronics : ElectronicModel
            Electronic state information from previous step.
        this_electronics : ElectronicModel
            Electronic state information from current step.
        last_delP : np.ndarray
            delP from the previous step. The current one must be in self.delP.
        """
        dt = self.dt
        H = self.hamiltonian_propagator(last_electronics, this_electronics)
        inv_mass = 1.0 / self.mass.reshape([-1, 1, 1])
        last_delV = last_delP * inv_mass
        this_delV = self.delP * inv_mass

        if self.augmented_integration == "exp":
            # trapezoid rule in the interaction picture
            eps, co = np.linalg.eigh(H)
            expiht = np.exp(-1j * dt * np.subtract.outer(eps, eps))

            RR = np.einsum("pi,xpq,qj->xij", co.conj(),
                           self.delR + 0.5 * dt * last_delV, co)
            self.delR = np.einsum("pi,xij,qj->xpq", co, RR * expiht,
                                  co.conj()) + 0.5 * dt * this_delV
        elif self.augmented_integration == "rk4":

            def ydot(RR: np.ndarray, t: float) -> np.ndarray:
                assert t >= 0.0 and t <= dt
                HR = np.einsum("pr,xrq->xpq", H, RR)
                RH = np.einsum("xpr,rq->xpq", RR, H)
                delV = last_delV + (this_delV - last_delV) * t / dt

                return -1j * (HR - RH) + delV

            nsteps = 4
            Rt = rk4(self.delR, ydot, 0.0, dt, nsteps)
            self.delR = Rt
        else:
            raise ConfigurationError(
                f"Unrecognized augmented integration method: {self.augmented_integration}"
            )

    def advance_delP(self, last_electronics: ElectronicModel_,
                     this_electronics: ElectronicModel_) -> None:
        """Propagate delP using Eq. (31) from Subotnik JCP 2011.

        Parameters
        ----------
        last_electronics : ElectronicModel
            Electronic state information from previous step.
        this_electronics : ElectronicModel
            Electronic state information from current step.
        """
        dt = self.dt
        H = self.hamiltonian_propagator(last_electronics, this_electronics)
        delF = 0.5 * (self.compute_delF(last_electronics) +
                      self.compute_delF(this_electronics))

        if self.augmented_integration == "exp":
            eps, co = np.linalg.eigh(H)

            expiht = np.exp(-1j * dt * np.subtract.outer(eps, eps))
            # integral of exp(i (eps_p - eps_q) t) over the time step
            kernel = dt * poisson_prob_scale(
                -1j * dt * np.subtract.outer(eps, eps))

            delF = np.einsum("pi,pqx,qj->xij", co.conj(), delF, co) * kernel
            PP = np.einsum("pi,xpq,qj->xij", co.conj(), self.delP, co)
            rho = np.einsum("pi,pq,qj->ij", co.conj(), self.rho, co)

            FF = 0.5 * (np.einsum("xik,kj->xij", delF, rho) +
                        np.einsum("ik,xkj->xij", rho, delF))

            Pt = (PP + FF) * expiht
            self.delP = np.einsum("pi,xij,qj->xpq", co, Pt, co.conj())
        elif self.augmented_integration == "rk4":
            dFrho_comm = np.einsum("prx,rq->xpq", delF, self.rho) + np.einsum(
                "pr,rqx->xpq", self.rho, delF)
            dFrho_comm *= 0.5

            def ydot(PP: np.ndarray, t: float) -> np.ndarray:
                assert t >= 0.0 and t <= dt
                HP = np.einsum("pr,xrq->xpq", H, PP)
                PH = np.einsum("xpr,rq->xpq", PP, H)

                return -1j * (HP - PH) + dFrho_comm

            nsteps = 4
            Pt = rk4(self.delP, ydot, 0.0, dt, nsteps)
            self.delP = Pt
        else:
            raise ConfigurationError(
                f"Unrecognized augmented integration method: {self.augmented_integration}"
            )
        return

    def time_derivative_coupling(
            self, last_electronics: ElectronicModel_,
            this_electronics: ElectronicModel_) -> np.ndarray:
        r"""Compute time derivative couplings at the middle of the step.

        These are :math:`T_{ij} = \langle \phi_i | d\phi_j/dt \rangle`.

        Parameters
        ----------
        last_electronics : ElectronicModel
            Electronic state information from previous step.
        this_electronics : ElectronicModel
            Electronic state information from current step.

        Returns
        -------
        np.ndarray
            Time derivative couplings, shape (nstates, nstates).
        """
        return -np.imag(
            self.hamiltonian_propagator(last_electronics, this_electronics))

    def advance_diagonal_moments(self, last_electronics: ElectronicModel_,
                                 this_electronics: ElectronicModel_) -> None:
        """Propagate only the diagonal of delR and delP, following Jain JCTC 2016.

        Each state's moments follow velocity Verlet in the basis of the previous step, and
        are then mixed according to the squared overlaps between the previous and the
        current states. The overlaps are computed from the derivative couplings.

        Parameters
        ----------
        last_electronics : ElectronicModel
            Electronic state information from previous step.
        this_electronics : ElectronicModel
            Electronic state information from current step.
        """
        dt = self.dt
        states = range(self.model.nstates)
        inv_mass = 1.0 / self.mass

        # overlap of last state i with this state j is exp(T dt), where T is antisymmetric
        T = self.time_derivative_coupling(last_electronics, this_electronics)
        eps, co = np.linalg.eigh(-1j * T)
        overlap = np.real((co * np.exp(1j * eps * dt)) @ co.conj().T)
        weights = overlap**2

        def relative_forces(electronics: ElectronicModel_) -> np.ndarray:
            return np.array([electronics.force(i) for i in states
                            ]) - self.force(electronics)

        populations = np.real(np.diag(self.rho)).reshape([-1, 1])
        last_F = relative_forces(last_electronics) * populations
        this_F = weights @ relative_forces(this_electronics) * populations

        R = np.real(self.delR[:, states, states]).T
        P = np.real(self.delP[:, states, states]).T
        R = R + (P + 0.5 * last_F * dt) * inv_mass * dt
        P = P + 0.5 * (last_F + this_F) * dt

        self.delR[:, states, states] = (weights.T @ R).T
        self.delP[:, states, states] = (weights.T @ P).T

    def direction_of_rescale(
            self,
            source: int,
            target: int,
            electronics: ElectronicModel_ | None = None) -> np.ndarray:
        """Return direction in which to rescale momentum.

        In Subotnik JCP 2011, they suggest to use the difference between the momenta on delP.
        Later versions use the derivative coupling, like FSSH. This is also used if the
        difference is zero, for example right after a collapse.

        Parameters
        ----------
        source : int
            Active state before hop.
        target : int
            Active state after hop.
        electronics : ElectronicModel, optional
            Electronic model information (ignored), by default None.

        Returns
        -------
        numpy.ndarray
            Unit vector pointing in direction of rescale.
        """
        out = self.delP[:, source, source] - self.delP[:, target, target]
        if self.rescale_direction == "coupling" or not np.any(out):
            return super().direction_of_rescale(source, target, electronics)
        if np.linalg.norm(np.imag(out)) >= IMAGINARY_NORM_TOLERANCE:
            raise ComputeError(
                "Rescale direction has unexpectedly large imaginary component: "
                f"{np.linalg.norm(np.imag(out)):.2e}")
        return np.real(out)

    def relative_moments(
        self, electronics: ElectronicModel_
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Get diagonal delR and delP, and forces relative to the active state.

        Parameters
        ----------
        electronics : ElectronicModel
            Electronic model information (forces).

        Returns
        -------
        tuple[np.ndarray, np.ndarray, np.ndarray]
            Relative delR, delP, and forces, each with shape (nstates, ndof).
        """
        states = range(self.model.nstates)
        R = np.real(self.delR[:, states, states]).T
        P = np.real(self.delP[:, states, states]).T
        F = np.array([electronics.force(i) for i in states])
        return R - R[self.state], P - P[self.state], F - F[self.state]

    def gamma_collapse(self,
                       electronics: ElectronicModel_ | None = None,
                       coupling: np.ndarray | None = None) -> np.ndarray:
        r"""Compute probability of collapse to each electronic state.

        With :math:`\delta R` and :math:`\delta F` relative to the active state
        :math:`\lambda`, the rate to remove state :math:`n` depends on collapse_rule:

        - "2011": :math:`\frac{1}{2} \delta F_n \cdot \delta R_n`, in which each component of
          :math:`\delta R_n` gets the sign of its product with :math:`\delta P_n`. This is
          Eq. (55) in Subotnik JCP 2011. This formula has some major problems and is tweaked
          or abandoned in future papers.
        - "2012": :math:`\frac{1}{2} \delta F_n \cdot \delta R_n - 2 |F_{\lambda n} \cdot
          \delta R_n|`
        - "2016": like "2012", but approximates :math:`F_{\lambda n}` as
          :math:`(E_\lambda - E_n) T_{\lambda n} v / v^2`, in which :math:`T` is the time
          derivative coupling. This is Eq. (54) in Jain JCTC 2016.

        Parameters
        ----------
        electronics : ElectronicModel, optional
            Electronic model information (forces), by default None.
        coupling : np.ndarray, optional
            Time derivative couplings, only used if collapse_rule is "2016". Computed from
            electronics by default.

        Returns
        -------
        numpy.ndarray
            Array of collapse probabilities for each state. Can be negative.
        """
        assert electronics is not None
        ddR, ddP, ddF = self.relative_moments(electronics)

        if self.collapse_rule == "2011":
            ddP = np.where(np.abs(ddP) == 0.0, ZERO_DIVISION_FLOOR, ddP)
            out = 0.5 * np.sum(ddF * ddR * np.sign(ddR / ddP), axis=1)
        else:
            if self.collapse_rule == "2012":
                mixing = np.sum(electronics.force_matrix[self.state] * ddR, axis=1)
            else:
                if coupling is None:
                    coupling = self.time_derivative_coupling(electronics, electronics)
                energies = np.real(np.diag(electronics.hamiltonian))
                v2 = np.dot(self.velocity, self.velocity)
                mixing = (energies[self.state] - energies) * coupling[self.state] * (
                    ddR @ self.velocity) / (v2 if v2 > 0.0 else 1.0)
            out = 0.5 * np.sum(ddF * ddR, axis=1) - 2.0 * np.abs(mixing)

        out[self.state] = 0.0  # zero out self collapse for safety

        return out * self.dt

    def gamma_reset(self, electronics: ElectronicModel_) -> np.ndarray:
        r"""Compute probability to reset the moments of each electronic state.

        The rate is :math:`-\frac{1}{2} \delta F_n \cdot \delta R_n`, except that there are no
        resets with the 2011 rule.

        Parameters
        ----------
        electronics : ElectronicModel
            Electronic model information (forces).

        Returns
        -------
        numpy.ndarray
            Array of reset probabilities for each state. Can be negative.
        """
        if self.collapse_rule == "2011":
            return np.zeros(self.model.nstates)
        ddR, _, ddF = self.relative_moments(electronics)
        return -0.5 * np.sum(ddF * ddR, axis=1) * self.dt

    def collapse(self, removed: int) -> None:
        """Remove a state from the density matrix and give its population to the active state.

        For a pure state, this is equivalent to scaling the amplitude of the active state as
        in the erratum of Landry JCP 2012.

        Parameters
        ----------
        removed : int
            Index of state to remove.
        """
        active = self.state
        populations = np.real(np.diag(self.rho))
        scale = np.ones(self.model.nstates)
        scale[active] = np.sqrt(1.0 + populations[removed] / populations[active])
        scale[removed] = 0.0
        self.rho *= np.outer(scale, scale)

    def reset_moments(self, state: int) -> None:
        """Set all moments that involve a state to zero.

        Parameters
        ----------
        state : int
            Index of state to reset.
        """
        self.shift_moments()
        for moment in (self.delR, self.delP):
            moment[:, state, :] = 0.0
            moment[:, :, state] = 0.0

    def surface_hopping(self, last_electronics: ElectronicModel_,
                        this_electronics: ElectronicModel_) -> None:
        """Specialized version of surface_hopping that handles collapsing.

        Parameters
        ----------
        last_electronics : ElectronicModel
            ElectronicStates from previous step.
        this_electronics : ElectronicModel
            ElectronicStates from current step.
        """
        # hops change the velocity, but the coupling should reflect the step that was taken
        coupling = self.time_derivative_coupling(last_electronics, this_electronics)

        SurfaceHoppingMD.surface_hopping(self, last_electronics,
                                         this_electronics)

        gamma = self.gamma_collapse(this_electronics, coupling)
        reset = self.gamma_reset(this_electronics)

        eta = np.zeros_like(gamma)
        for i in range(self.model.nstates):
            if i == self.state:
                continue
            e = self.random()
            eta[i] = e

            if e < gamma[i]:
                self.collapse(i)
                self.tracer.record_event(
                    {
                        "time": self.time,
                        "removed": i,
                        "gamma": gamma[i],
                        "eta": eta
                    },
                    event_type="collapse")

            if e < max(gamma[i], reset[i]):
                self.reset_moments(i)

    def hop_update(self, hop_from: int, hop_to: int) -> None:
        """Update delR and delP after hops.

        Parameters
        ----------
        hop_from : int
            State index before hop.
        hop_to : int
            State index after hop.
        """
        if self.moments_after_hop == "zero":
            self.delR[:, :, :] = 0.0
            self.delP[:, :, :] = 0.0
        else:
            self.shift_moments(hop_to)
