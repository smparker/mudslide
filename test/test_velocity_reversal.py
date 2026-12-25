#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Tests for reversing the velocity after frustrated hops"""

import numpy as np
import pytest

import mudslide
from mudslide.exceptions import ConfigurationError


class TwoPlanes(mudslide.models.DiabaticModel_):
    """Two states with a large gap, constant forces, and a coupling along x only"""

    def __init__(self, active_force, target_force):
        super().__init__(nstates=2, ndof=2)
        self.mass = np.array([1000.0, 3000.0])
        self.slopes = -np.array([active_force, target_force])

    def V(self, X):
        coupling = 1e-3 * X[0]
        return np.array([[self.slopes[0] * X[0], coupling],
                         [coupling, 1.0 + self.slopes[1] * X[0]]])

    def dV(self, X):
        out = np.zeros([2, 2, 2])
        out[0] = [[self.slopes[0], 1e-3], [1e-3, self.slopes[1]]]
        return out


def frustrated_hop(active_force, target_force, **options):
    """Try to hop up without enough energy, moving in the positive x direction"""
    traj = mudslide.SurfaceHoppingMD(TwoPlanes(active_force, target_force), [0.0, 0.0],
                                     [0.01, 0.02], 0, dt=1, **options)
    traj.electronics = traj.model.update(traj.position, gradients=traj.needed_gradients(),
                                         couplings=traj.needed_couplings())
    energy = traj.kinetic_energy()
    traj.hop_to_it([{"target": 1, "weight": 1.0, "zeta": 0.0, "prob": 1.0}], traj.electronics)
    assert traj.state == 0
    assert traj.kinetic_energy() == pytest.approx(energy)
    event, = traj.tracer.events["frustrated_hop"]
    was_reversed = traj.velocity[0] < 0.0
    assert event["reversed"] == was_reversed
    np.testing.assert_allclose(traj.velocity, [-0.01 if was_reversed else 0.01, 0.02])
    return was_reversed


@pytest.mark.parametrize("active_force,target_force,jasper,jain", [
    (0.01, 0.01, False, False),
    (-0.01, 0.01, False, False),
    (0.01, -0.01, True, True),
    (-0.01, -0.01, True, False),
])
def test_rules(active_force, target_force, jasper, jain):
    """The target force has to oppose the velocity and, for jain, the active force"""
    assert not frustrated_hop(active_force, target_force)
    assert not frustrated_hop(active_force, target_force, velocity_reversal="none")
    assert frustrated_hop(active_force, target_force, velocity_reversal="jasper") == jasper
    assert frustrated_hop(active_force, target_force, velocity_reversal="jain") == jain


def test_reverse_component():
    """Momentum along a general direction is reversed, and unchanged perpendicular to it"""
    traj = mudslide.SurfaceHoppingMD(TwoPlanes(0.0, 0.0), [0.0, 0.0], [0.01, 0.02], 0, dt=1)
    direction, normal = np.array([1.0, 2.0]), np.array([2.0, -1.0])
    before = traj.velocity.copy()
    energy = traj.kinetic_energy()
    traj.reverse_component(direction)
    assert np.dot(traj.velocity, direction) == pytest.approx(-np.dot(before, direction))
    assert np.dot(traj.mass * traj.velocity, normal) == pytest.approx(
        np.dot(traj.mass * before, normal))
    assert traj.kinetic_energy() == pytest.approx(energy)


@pytest.mark.parametrize("cls", [mudslide.SurfaceHoppingMD, mudslide.AugmentedFSSH])
def test_trajectories(cls):
    """Reversals happen, conserve energy, and change the outcome"""

    def run(**options):
        final = []
        for seed in range(60):
            traj = cls(mudslide.models.TullySimpleAvoidedCrossing(), [-6.0], [0.004], 0,
                       dt=10, bounds=[[-7.0], [7.0]], seed_sequence=seed, **options)
            log = traj.simulate()
            assert log[-1]["energy"] == pytest.approx(log[0]["energy"], abs=1e-4)
            events.extend(log.events.get("frustrated_hop", []))
            final.append(traj.position[0])
        return np.array(final)

    events = []
    without = run()
    assert not any(event["reversed"] for event in events)
    with_reversal = run(velocity_reversal="jasper")
    assert any(event["reversed"] for event in events)
    assert np.any(np.sign(without) != np.sign(with_reversal))


def test_invalid_rule():
    """Typos are reported"""
    with pytest.raises(ConfigurationError, match="velocity_reversal"):
        mudslide.SurfaceHoppingMD(TwoPlanes(0.0, 0.0), [0.0, 0.0], [0.0, 0.0], 0, dt=1,
                                  velocity_reversal="always")
