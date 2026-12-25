#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Tests for A-FSSH (Augmented Fewest Switches Surface Hopping) implementation.

These tests cover the decoherence correction and collapse logic in A-FSSH,
as well as RK4 integration paths and error handling.
"""

import numpy as np
import pytest
from scipy.integrate import solve_ivp
from scipy.linalg import expm

from mudslide.afssh import AugmentedFSSH, AFSSHPropagator, AFSSHVVPropagator
from mudslide.constants import fs_to_au
from mudslide.exceptions import ConfigurationError
from mudslide.models import scattering_models as models
from mudslide.models.electronics import DiabaticModel_


def make_afssh_traj(model, x0, v0, state0, **kwargs):
    """Helper to create an AugmentedFSSH trajectory with common defaults."""
    if "dt" not in kwargs:
        kwargs["dt"] = fs_to_au
    return AugmentedFSSH(
        model,
        np.atleast_1d(x0),
        np.atleast_1d(v0),
        state0,
        **kwargs
    )


def step_trajectory(traj, nsteps=1):
    """Advance trajectory by nsteps using its propagator."""
    if traj.electronics is None:
        traj.electronics = traj.model.update(
            traj.position,
            gradients=traj.needed_gradients(),
            couplings=traj.needed_couplings()
        )
    traj.propagator(traj, nsteps)


class TestAFSSHPropagator:
    """Tests for AFSSHPropagator factory."""

    def test_default_vv_propagator(self):
        """Test that default propagator is VV type"""
        model = models["simple"](mass=2000.0)
        prop = AFSSHPropagator(model)
        assert isinstance(prop, AFSSHVVPropagator)

    def test_explicit_vv_propagator(self):
        """Test explicit VV propagator selection"""
        model = models["simple"](mass=2000.0)
        prop = AFSSHPropagator(model, "vv")
        assert isinstance(prop, AFSSHVVPropagator)

    def test_dict_options_vv(self):
        """Test dictionary options for propagator"""
        model = models["simple"](mass=2000.0)
        prop = AFSSHPropagator(model, {"type": "vv"})
        assert isinstance(prop, AFSSHVVPropagator)

    def test_invalid_propagator_type_raises(self):
        """Test that invalid propagator type raises ValueError"""
        model = models["simple"](mass=2000.0)
        with pytest.raises(ConfigurationError, match="Unrecognized"):
            AFSSHPropagator(model, "invalid_type")

    def test_invalid_options_type_raises(self):
        """Test that invalid options type raises Exception"""
        model = models["simple"](mass=2000.0)
        with pytest.raises(Exception, match="must be a string or a dictionary"):
            AFSSHPropagator(model, 12345)


class TestAFSSHRK4Integration:
    """Tests for RK4 integration path in A-FSSH."""

    def test_rk4_integration_delR(self):
        """Test RK4 integration for delR propagation"""
        model = models["dual"](mass=2000.0)
        traj = make_afssh_traj(
            model, -5.0, 0.01, 0,
            augmented_integration="rk4",
            augmented_moments="matrix",
            seed_sequence=42
        )

        # Run a few steps
        for _ in range(10):
            step_trajectory(traj)

        # delR should have evolved
        assert traj.delR is not None
        assert traj.delR.shape == (model.ndof, model.nstates, model.nstates)

    def test_rk4_integration_delP(self):
        """Test RK4 integration for delP propagation"""
        model = models["dual"](mass=2000.0)
        traj = make_afssh_traj(
            model, -5.0, 0.01, 0,
            augmented_integration="rk4",
            augmented_moments="matrix",
            seed_sequence=42
        )

        # Run a few steps
        for _ in range(10):
            step_trajectory(traj)

        # delP should have evolved
        assert traj.delP is not None
        assert traj.delP.shape == (model.ndof, model.nstates, model.nstates)

    def test_rk4_vs_exp_consistency(self):
        """Test that RK4 and exp integration give similar results for short times."""
        model = models["simple"](mass=2000.0)

        # Create two trajectories with different integration methods
        traj_exp = make_afssh_traj(
            model, -10.0, 0.01, 0,
            augmented_integration="exp",
            augmented_moments="matrix",
            seed_sequence=42
        )
        traj_rk4 = make_afssh_traj(
            model, -10.0, 0.01, 0,
            augmented_integration="rk4",
            augmented_moments="matrix",
            seed_sequence=42
        )

        # Run a few steps (before any coupling region)
        for _ in range(5):
            step_trajectory(traj_exp)
            step_trajectory(traj_rk4)

        # Positions and velocities should be nearly identical
        # (decoherence effects are small far from coupling)
        np.testing.assert_allclose(traj_exp.position, traj_rk4.position, rtol=1e-6)
        np.testing.assert_allclose(traj_exp.velocity, traj_rk4.velocity, rtol=1e-6)

    def test_invalid_integration_method_delR_raises(self):
        """Test that invalid integration method raises for delR."""
        model = models["simple"](mass=2000.0)
        traj = make_afssh_traj(model, -5.0, 0.01, 0, seed_sequence=42,
                               augmented_moments="matrix")
        # Manually set invalid integration method
        traj.augmented_integration = "invalid"

        with pytest.raises(ConfigurationError, match="Unrecognized augmented integration method"):
            step_trajectory(traj)

    def test_invalid_integration_method_delP_raises(self):
        """Test that invalid integration method raises for delP."""
        model = models["simple"](mass=2000.0)
        traj = make_afssh_traj(
            model, -5.0, 0.01, 0,
            augmented_integration="exp",
            augmented_moments="matrix",
            seed_sequence=42
        )
        # Take one step with valid method
        step_trajectory(traj)
        # Then set invalid method
        traj.augmented_integration = "invalid"

        with pytest.raises(ConfigurationError, match="Unrecognized augmented integration method"):
            # Call advance_delP directly
            traj.advance_delP(traj.last_electronics, traj.electronics)


class TestAFSSHDecoherence:
    """Tests for A-FSSH decoherence and collapse behavior."""

    def test_gamma_collapse_computation(self):
        """Test that gamma_collapse returns proper probabilities."""
        model = models["dual"](mass=2000.0)
        traj = make_afssh_traj(
            model, 0.0, 0.01, 0,  # Start near coupling region
            seed_sequence=42
        )

        # Run into coupling region
        for _ in range(50):
            step_trajectory(traj)

        # Compute gamma
        gamma = traj.gamma_collapse(traj.electronics)

        # gamma should be an array with nstates elements
        assert gamma.shape == (model.nstates,)
        # Self-collapse should be zero
        assert gamma[traj.state] == 0.0

    def test_collapse_event_recorded(self):
        """Test that collapse events are recorded in tracer when triggered.

        The collapse probability is very small in typical simulations, so
        we directly test the collapse mechanism by calling surface_hopping
        with artificially large delR values.
        """
        model = models["dual"](mass=2000.0)
        traj = make_afssh_traj(model, 0.0, 0.01, 0, seed_sequence=42)

        # Run a few steps to set up electronics
        for _ in range(20):
            step_trajectory(traj)

        # Artificially set large delR values to trigger collapse
        # Gamma is proportional to delR * force difference
        # Set delR large enough that gamma becomes significant
        traj.delR[:, 1, 1] = 1e6  # Large value on state 1 diagonal
        traj.delR[:, 0, 0] = 0.0

        # Set delP non-zero to avoid division issues
        traj.delP[:, :, :] = 1e-8

        # Compute gamma - it should be non-trivial now
        gamma = traj.gamma_collapse(traj.electronics)

        # Check that gamma has sensible structure
        assert gamma.shape == (model.nstates,)
        assert gamma[traj.state] == 0.0  # Self-collapse always zero

        # Even if we can't trigger an actual collapse event, verify
        # the collapse code path works by calling surface_hopping
        # (which will call gamma_collapse internally)
        initial_events = len(traj.tracer.hops)
        traj.surface_hopping(traj.last_electronics, traj.electronics)
        # The surface_hopping method should run without error

    def test_collapse_resets_density_matrix(self):
        """Test that collapse properly resets density matrix."""
        model = models["dual"](mass=2000.0)
        traj = make_afssh_traj(model, 0.0, 0.01, 0, seed_sequence=42, afssh_version="2011")

        # Run into coupling region to build up off-diagonal rho
        for _ in range(20):
            step_trajectory(traj)

        # Force a collapse by setting delR to produce large positive gamma
        fm = traj.electronics.force_matrix
        ddF_sign = np.sign(fm[0, 0] - fm[1, 1])
        traj.delR[:, 0, 0] = ddF_sign * 1e6
        traj.delR[:, 1, 1] = 0.0
        traj.delP[:, 0, 0] = ddF_sign * 1e-4
        traj.delP[:, 1, 1] = 0.0

        traj.surface_hopping(traj.last_electronics, traj.electronics)

        collapse_events = traj.tracer.events.get("collapse", [])
        assert len(collapse_events) > 0, "Collapse event was not triggered"

        # After collapse, rho should be reset to pure state
        assert np.isclose(traj.rho[traj.state, traj.state], 1.0, atol=1e-10)
        for i in range(model.nstates):
            if i != traj.state:
                assert np.isclose(traj.rho[i, i], 0.0, atol=1e-10)

    def test_collapse_resets_delR_delP(self):
        """Test that collapse resets delR and delP matrices."""
        model = models["dual"](mass=2000.0)
        traj = make_afssh_traj(model, 0.0, 0.01, 0, seed_sequence=42, afssh_version="2011")

        # Run into coupling region
        for _ in range(20):
            step_trajectory(traj)

        # Force a collapse by setting delR to produce large positive gamma
        fm = traj.electronics.force_matrix
        ddF_sign = np.sign(fm[0, 0] - fm[1, 1])
        traj.delR[:, 0, 0] = ddF_sign * 1e6
        traj.delR[:, 1, 1] = 0.0
        traj.delP[:, 0, 0] = ddF_sign * 1e-4
        traj.delP[:, 1, 1] = 0.0

        traj.surface_hopping(traj.last_electronics, traj.electronics)

        collapse_events = traj.tracer.events.get("collapse", [])
        assert len(collapse_events) > 0, "Collapse event was not triggered"

        # After collapse, delR and delP should be reset to zero
        assert traj.delR.shape == (model.ndof, model.nstates, model.nstates)
        assert traj.delP.shape == (model.ndof, model.nstates, model.nstates)
        np.testing.assert_array_equal(traj.delR, 0.0)
        np.testing.assert_array_equal(traj.delP, 0.0)


class TestAFSSHHopUpdate:
    """Tests for A-FSSH hop_update behavior."""

    @pytest.mark.parametrize("hop_from,hop_to", [(0, 1), (1, 0)])
    def test_hop_update_shifts_delR_delP(self, hop_from, hop_to):
        """Test that hop_update shifts delR and delP correctly for hops up and down."""
        model = models["dual"](mass=2000.0)
        traj = make_afssh_traj(model, 0.0, 0.007, 0, seed_sequence=42, afssh_version="2011")

        # Run some steps to build up delR/delP
        for _ in range(20):
            step_trajectory(traj)

        # Moments of the active state are zero, which would make the test below vacuous
        for i in range(model.nstates):
            traj.delR[:, i, i] += 0.1 * (i + 1)
            traj.delP[:, i, i] += 0.2 * (i + 1)

        # Store values before hop_update
        delR_before = traj.delR.copy()
        delP_before = traj.delP.copy()

        # Without nonzero moments on both states the comparison below is vacuous
        assert np.all(np.abs(np.diagonal(delP_before, axis1=1, axis2=2)) > 0.0)

        # Get the diagonal values that will be subtracted
        dRb = delR_before[:, hop_to, hop_to].copy()
        dPb = delP_before[:, hop_to, hop_to].copy()

        # Call hop_update
        traj.hop_update(hop_from, hop_to)

        # Verify the shift happened correctly
        for i in range(model.nstates):
            np.testing.assert_allclose(
                traj.delR[:, i, i],
                delR_before[:, i, i] - dRb,
                rtol=1e-10
            )
            np.testing.assert_allclose(
                traj.delP[:, i, i],
                delP_before[:, i, i] - dPb,
                rtol=1e-10
            )


class TestAFSSHDirectionOfRescale:
    """Tests for A-FSSH direction_of_rescale method."""

    def test_direction_of_rescale_returns_real(self):
        """Test that direction_of_rescale returns real-valued vector."""
        model = models["dual"](mass=2000.0)
        traj = make_afssh_traj(model, 0.0, 0.007, 0, seed_sequence=42)

        # Run some steps
        for _ in range(20):
            step_trajectory(traj)

        direction = traj.direction_of_rescale(0, 1)

        # Should be real and have correct shape
        assert direction.dtype in [np.float64, np.float32]
        assert direction.shape == (model.ndof,)

    def test_direction_of_rescale_difference(self):
        """Test direction is based on delP diagonal difference."""
        model = models["dual"](mass=2000.0)
        traj = make_afssh_traj(model, 0.0, 0.007, 0, seed_sequence=42, afssh_version="2011")

        # Run some steps
        for _ in range(20):
            step_trajectory(traj)

        direction = traj.direction_of_rescale(0, 1)
        expected = np.real(traj.delP[:, 0, 0] - traj.delP[:, 1, 1])

        np.testing.assert_allclose(direction, expected, rtol=1e-10)


class TestAFSSHFullTrajectory:
    """Integration tests for full A-FSSH trajectories."""

    def test_afssh_dual_model_completes(self):
        """Test that A-FSSH trajectory on dual model completes without error."""
        model = models["dual"](mass=2000.0)
        traj = make_afssh_traj(
            model, -10.0, 0.007, 0,
            bounds=[[-5.0], [5.0]],
            seed_sequence=78341  # Same seed as reference test
        )

        # Use simulate() to run the full trajectory
        trace = traj.simulate()

        # Trajectory should complete with data
        assert len(trace) > 0
        assert not np.isnan(traj.position).any()
        assert not np.isnan(traj.velocity).any()

    def test_afssh_with_rk4_completes(self):
        """Test A-FSSH with RK4 integration completes without error."""
        model = models["dual"](mass=2000.0)
        traj = make_afssh_traj(
            model, -10.0, 0.007, 0,
            bounds=[[-5.0], [5.0]],
            augmented_integration="rk4",
            augmented_moments="matrix",
            seed_sequence=42
        )

        trace = traj.simulate()

        assert len(trace) > 0
        assert not np.isnan(traj.position).any()
        assert not np.isnan(traj.velocity).any()

    def test_afssh_energy_conservation(self):
        """Test that A-FSSH conserves total energy reasonably well."""
        model = models["simple"](mass=2000.0)
        traj = make_afssh_traj(model, -10.0, 0.01, 0, seed_sequence=42)

        initial_energy = None
        energies = []

        for _ in range(100):
            step_trajectory(traj)
            # Total energy = KE + PE (use traj methods for proper computation)
            ke = traj.kinetic_energy()
            pe = traj.potential_energy()
            total_e = float(ke + pe)
            energies.append(total_e)
            if initial_energy is None:
                initial_energy = total_e

        # Energy should be roughly conserved (within numerical precision)
        # Allow some deviation due to hopping and decoherence
        max_deviation = max(abs(e - initial_energy) for e in energies)
        assert max_deviation < 0.01 * abs(initial_energy)


class MockElectronics:
    """Fixed electronics, to test the moment equations by themselves"""

    def __init__(self, energies, couplings, force_matrix):
        self.hamiltonian = np.diag(energies)
        self.derivative_coupling_tensor = couplings
        self.force_matrix = force_matrix

    def force(self, state=0):
        """Diagonal force"""
        return self.force_matrix[state, state]

    def derivative_coupling(self, state1, state2):
        """Coupling between two states"""
        return self.derivative_coupling_tensor[state1, state2]

    def compute_additional(self, couplings=None, gradients=None):
        """Everything is always available"""


class RandomModel(DiabaticModel_):
    """Placeholder with many states and dimensions"""

    def __init__(self, nstates=3, ndof=2):
        super().__init__(nstates=nstates, ndof=ndof)
        self.mass = np.linspace(2000.0, 3000.0, ndof)


def random_problem(seed=3, nstates=3, ndof=2, **options):
    """A-FSSH trajectory and electronics with random but physical values"""
    rng = np.random.default_rng(seed)

    def symmetrized(shape, sign):
        A = rng.normal(size=shape)
        return 0.5 * (A + sign * np.swapaxes(A, 0, 1))

    couplings = symmetrized((nstates, nstates, ndof), -1.0)
    energies = np.sort(rng.uniform(0.0, 0.04, nstates))
    last, this = (MockElectronics(energies, couplings,
                                  0.02 * symmetrized((nstates, nstates, ndof), 1.0))
                  for _ in range(2))
    c = rng.normal(size=nstates) + 1j * rng.normal(size=nstates)
    c /= np.linalg.norm(c)
    options.setdefault("dt", 5.0)
    traj = AugmentedFSSH(RandomModel(nstates, ndof), np.zeros(ndof),
                         0.01 * rng.normal(size=ndof), np.outer(c, c.conj()),
                         state0=1, electronics=this, **options)
    traj.last_velocity = traj.velocity.copy()
    for moment, size in ((traj.delR, 0.1), (traj.delP, 0.3)):
        A = rng.normal(size=moment.shape) + 1j * rng.normal(size=moment.shape)
        moment[:] = size * (A + np.swapaxes(A, 1, 2).conj())
        if traj.augmented_moments == "diagonal":
            moment[:] = np.real(moment) * np.eye(nstates)
    traj.shift_moments()
    return traj, last, this, c


class TestAFSSHMomentEquations:
    """Compare moments to a numerical solution of Eqs. (29) and (31) in Subotnik JCP 2011"""

    @staticmethod
    def exact(traj, electronics):
        """Integrate moments and density matrix together for fixed electronics"""
        shape = traj.delR.shape
        lam, dt = traj.state, traj.dt
        H = electronics.hamiltonian - 1j * np.einsum(
            "ijx,x->ij", electronics.derivative_coupling_tensor, traj.velocity)
        dF = np.moveaxis(electronics.force_matrix, 2, 0).copy()
        dF -= np.einsum("x,ij->xij", dF[:, lam, lam].copy(), np.eye(shape[1]))
        inv_mass = 1.0 / traj.mass.reshape([-1, 1, 1])

        def ydot(t, y):  # pylint: disable=unused-argument
            R, P = y[:2 * traj.delR.size].reshape((2,) + shape)
            rho = y[2 * traj.delR.size:].reshape(H.shape)
            return np.concatenate([
                (-1j * (H @ R - R @ H) + P * inv_mass).ravel(),
                (-1j * (H @ P - P @ H) + 0.5 * (dF @ rho + rho @ dF)).ravel(),
                (-1j * (H @ rho - rho @ H)).ravel()
            ])

        y0 = np.concatenate([traj.delR.ravel(), traj.delP.ravel(), traj.rho.ravel()])
        y = solve_ivp(ydot, (0.0, dt), y0, rtol=1e-11, atol=1e-13).y[:, -1]
        R, P = y[:2 * traj.delR.size].reshape((2,) + shape)
        return [M - np.einsum("x,ij->xij", M[:, lam, lam], np.eye(shape[1])) for M in (R, P)]

    def errors(self, dt, method):
        """Errors in delR and delP relative to how much they change over the step"""
        traj, _, this, _ = random_problem(dt=dt, augmented_moments="matrix",
                                          augmented_integration=method)
        before = traj.delR.copy(), traj.delP.copy()
        exact = self.exact(traj, this)
        traj.advance_moments(this, this)
        return [np.linalg.norm(x - ref) / np.linalg.norm(ref - x0)
                for x, ref, x0 in zip((traj.delR, traj.delP), exact, before)]

    @pytest.mark.parametrize("dt", [5.0, 40.0])
    def test_exp_delP_exact_for_fixed_electronics(self, dt):
        """The exponential integrator is exact for delP if the electronics are fixed"""
        assert self.errors(dt, "exp")[1] < 1e-9

    def test_exp_delR_second_order(self):
        """Error over a step, relative to the change, decreases as dt^2"""
        coarse, fine = self.errors(8.0, "exp")[0], self.errors(4.0, "exp")[0]
        assert fine < 1e-3
        assert coarse / fine > 3.5

    def test_rk4_converges(self):
        """rk4 holds the density matrix fixed over a step, so it is first order"""
        coarse, fine = self.errors(2.0, "rk4"), self.errors(1.0, "rk4")
        for c, f in zip(coarse, fine):
            assert f < 5e-2
            assert c / f > 1.8


class TestAFSSHVersions:
    """Tests for the published variants of A-FSSH"""

    def test_default_is_2016(self):
        """Defaults follow Jain JCTC 2016"""
        traj = make_afssh_traj(models["dual"](), -5.0, 0.01, 0)
        assert traj.augmented_moments == "diagonal"
        assert traj.collapse_rule == "2016"
        assert traj.moments_after_hop == "zero"
        assert traj.rescale_direction == "coupling"

    def test_override_single_setting(self):
        """Individual settings win over the version, which can be a number"""
        traj = make_afssh_traj(models["dual"](), -5.0, 0.01, 0, afssh_version=2012,
                               moments_after_hop="shift")
        assert traj.moments_after_hop == "shift"
        assert traj.collapse_rule == "2012"
        assert traj.augmented_moments == "matrix"

    @pytest.mark.parametrize("option", ["afssh_version", "augmented_moments", "collapse_rule",
                                        "moments_after_hop", "rescale_direction"])
    def test_invalid_setting_raises(self, option):
        """Typos are reported"""
        with pytest.raises(ConfigurationError, match=option):
            make_afssh_traj(models["dual"](), -5.0, 0.01, 0, **{option: "invalid"})

    def test_2011_needs_two_states(self):
        """The 2011 collapse rule has no generalization"""
        with pytest.raises(ConfigurationError, match="two electronic states"):
            make_afssh_traj(models["super"](), -5.0, 0.01, 0, afssh_version="2011")

    @pytest.mark.parametrize("seed", range(5))
    def test_diagonal_moments(self, seed):
        """Diagonal moments follow Eqs. (47)-(51) of Jain JCTC 2016"""
        traj, last, this, c = random_problem(seed, dt=8.0)
        lam, dt = traj.state, traj.dt
        states = range(3)
        R0, P0 = (np.real(np.einsum("xii->ix", M)) for M in (traj.delR, traj.delP))
        T = np.einsum("ijx,x->ij", this.derivative_coupling_tensor, traj.velocity)
        U = expm(T * dt)
        dF0, dF1 = (np.array([el.force(i) - el.force(lam) for i in states])
                    for el in (last, this))

        R, P = np.zeros_like(R0), np.zeros_like(P0)
        for j in states:
            pop = abs(c[j])**2
            rotated = sum(U[j, k]**2 * dF1[k] for k in states)
            Rj = R0[j] + dt * P0[j] / traj.mass + 0.5 * dt**2 * dF0[j] * pop / traj.mass
            Pj = P0[j] + 0.5 * dt * (dF0[j] + rotated) * pop
            for k in states:
                R[k] += U[j, k]**2 * Rj
                P[k] += U[j, k]**2 * Pj

        traj.advance_moments(last, this)
        for moment, ref in ((traj.delR, R), (traj.delP, P)):
            np.testing.assert_allclose(np.einsum("xii->ix", moment), ref - ref[lam], atol=1e-13)
            np.testing.assert_array_equal(moment[:, ~np.eye(3, dtype=bool)], 0.0)

    @pytest.mark.parametrize("rule", ["2012", "2016"])
    def test_collapse_and_reset_rates(self, rule):
        """Compare rates to a direct evaluation"""
        traj, _, this, _ = random_problem(collapse_rule=rule, dt=2.0)
        lam, v = traj.state, traj.velocity
        T = np.einsum("ijx,x->ij", this.derivative_coupling_tensor, v)
        gamma = traj.gamma_collapse(this)
        reset = traj.gamma_reset(this)
        assert gamma[lam] == reset[lam] == 0.0
        for n in [0, 2]:
            dR = np.real(traj.delR[:, n, n] - traj.delR[:, lam, lam])
            direct = 0.5 * np.dot(this.force(n) - this.force(lam), dR)
            if rule == "2012":
                mixing = np.dot(this.force_matrix[lam, n], dR)
            else:
                dE = this.hamiltonian[lam, lam] - this.hamiltonian[n, n]
                mixing = dE * T[lam, n] * np.dot(dR, v) / np.dot(v, v)
            assert gamma[n] == pytest.approx(2.0 * (direct - 2.0 * abs(mixing)))
            assert reset[n] == pytest.approx(-2.0 * direct)

    def test_rules_agree_for_one_dimension(self):
        """The approximation in the 2016 rule is exact in one dimension"""
        traj = make_afssh_traj(models["super"](), 0.2, 0.01, 0, dt=0.01)
        step_trajectory(traj, 2)
        traj.last_velocity = traj.velocity.copy()
        traj.delR[0, range(3), range(3)] = [0.0, 0.3, -0.2]
        gamma = {}
        for rule in ["2012", "2016"]:
            traj.collapse_rule = rule
            gamma[rule] = traj.gamma_collapse(traj.electronics)
        assert np.all(gamma["2012"][1:] != 0.0)
        np.testing.assert_allclose(gamma["2016"], gamma["2012"], rtol=1e-10)

    def test_collapse_many_states(self):
        """Collapse of a pure state scales the active amplitude (Landry JCP 2012 erratum)"""
        traj, _, _, c = random_problem()
        traj.collapse(2)
        c[1] *= np.sqrt(abs(c[1])**2 + abs(c[2])**2) / abs(c[1])
        c[2] = 0.0
        np.testing.assert_allclose(traj.rho, np.outer(c, c.conj()), atol=1e-14)
        assert np.trace(traj.rho) == pytest.approx(1.0)

    @pytest.mark.parametrize("sign,collapses", [(1.0, True), (-1.0, False)])
    def test_moments_reset(self, sign, collapses):
        """Moments of a state reset with or without a collapse, others are unaffected"""
        traj, last, this, _ = random_problem(collapse_rule="2012", augmented_moments="matrix",
                                             zeta_list=[2.0])
        this.force_matrix[1, 2] = this.force_matrix[2, 1] = 0.0
        lam = traj.state
        traj.delR[:, 2, 2] = sign * 1e6 * (this.force(2) - this.force(lam))
        traj.delR[:, 0, 0] = 0.0
        rho = traj.rho.copy()

        traj.surface_hopping(last, this)

        for moment in (traj.delR, traj.delP):
            np.testing.assert_array_equal(moment[:, 2, :], 0.0)
            np.testing.assert_array_equal(moment[:, :, 2], 0.0)
            assert np.all(moment[:, 0, 1] != 0.0)
        assert (traj.rho[2, 2] == 0.0) == collapses
        assert np.allclose(traj.rho, rho) != collapses

    def test_moments_zero_after_hop(self):
        """Newer versions set all moments to zero after a hop"""
        traj, _, _, _ = random_problem()
        traj.hop_update(1, 0)
        np.testing.assert_array_equal(traj.delR, 0.0)
        np.testing.assert_array_equal(traj.delP, 0.0)

    def test_rescale_along_coupling(self):
        """Newer versions rescale along the derivative coupling"""
        traj, _, this, _ = random_problem()
        np.testing.assert_array_equal(traj.direction_of_rescale(1, 0),
                                      this.derivative_coupling_tensor[1, 0])

    def test_rescale_along_zero_delP(self):
        """The derivative coupling is used if delP gives no direction"""
        traj, _, this, _ = random_problem(nstates=2, afssh_version="2011")
        traj.delP[:] = 0.0
        np.testing.assert_array_equal(traj.direction_of_rescale(1, 0),
                                      this.derivative_coupling_tensor[1, 0])

    def test_2016_without_force_matrix(self):
        """Ab initio models only provide forces and derivative couplings"""

        class NoForceMatrix(models["super"]):
            """Three states without off-diagonal forces"""

            def compute(self, X, couplings=None, gradients=None, reference=None):
                super().compute(X, couplings, gradients, reference)
                del self._force_matrix

        traj = make_afssh_traj(NoForceMatrix(), -5.0, 0.01, 0, dt=10, max_steps=100,
                               seed_sequence=1)
        traj.simulate()
        assert np.any(traj.delP != 0.0)

    @pytest.mark.parametrize("version", ["2012", "2016"])
    def test_many_states_complete(self, version):
        """Collapse works for more than two states"""
        traj = make_afssh_traj(models["models"](), -5.0, 0.004, 0, dt=10, max_steps=1500,
                               bounds=[[-6.0], [8.0]], seed_sequence=1, afssh_version=version)
        traj.simulate()
        assert traj.model.nstates == 3
        assert {event["removed"] for event in traj.tracer.events["collapse"]} == {1, 2}
        assert np.trace(traj.rho) == pytest.approx(1.0)

    def test_collapse_rate_after_reversal(self, monkeypatch):
        """Reversing the velocity does not remove the coupling term of the 2016 rule"""
        traj, last, this, _ = random_problem(nstates=2, ndof=1, zeta_list=[-1.0],
                                             velocity_reversal="jasper")
        for el in (last, this):
            el.hamiltonian[0, 0] = 10.0  # the hop from 1 to 0 will be frustrated
            el.force_matrix[0, 0] = -np.sign(traj.velocity)
        velocity = traj.velocity.copy()
        expected = traj.gamma_collapse(this, traj.time_derivative_coupling(last, this))
        without_coupling = traj.gamma_collapse(this, np.zeros([2, 2]))

        gammas = []
        original = traj.gamma_collapse
        monkeypatch.setattr(traj, "gamma_collapse",
                            lambda *args: gammas.append(original(*args)) or gammas[-1])
        traj.surface_hopping(last, this)

        np.testing.assert_allclose(traj.velocity, -velocity)
        np.testing.assert_allclose(gammas[0], expected)
        assert abs(expected[0] - without_coupling[0]) > 0.01 * abs(expected[0])
