#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Unit testing for OpenMM functionalities"""

import numpy as np
import os
import shutil
import pytest

import mudslide
import yaml

testdir = os.path.dirname(__file__)
_refdir = os.path.join(testdir, "ref", "scattering_models")

def get_ref_data(model_name, nstates, ndof):
    H_ref = np.loadtxt(os.path.join(_refdir, model_name, "H.txt"))
    force_ref = np.loadtxt(os.path.join(_refdir, model_name, "force.txt"))
    dc_ref = np.loadtxt(os.path.join(_refdir, model_name, "dc.txt")).reshape([nstates, nstates, ndof])

    return H_ref, force_ref, dc_ref

def test_subotnik_model_w():
    model = mudslide.models.SubotnikModelW()

    assert model.ndof == 1
    assert model.nstates == 8

    X = np.zeros([1])
    X[:] = -0.5

    model.compute(X, reference=np.eye(model.nstates))

    H = model.hamiltonian
    force = model.force()
    dc = model._derivative_coupling

    H_ref, force_ref, dc_ref = get_ref_data('model_w', model.nstates, model.ndof)

    assert np.allclose(H, H_ref)
    assert np.allclose(force, force_ref)
    assert np.allclose(dc, dc_ref)

def test_subotnik_model_z():
    model = mudslide.models.SubotnikModelZ()

    assert model.ndof == 1
    assert model.nstates == 8

    X = np.zeros([1])
    X[:] = -0.5

    model.compute(X, reference=np.eye(model.nstates))

    H = model.hamiltonian
    force = model.force()
    dc = model._derivative_coupling

    H_ref, force_ref, dc_ref = get_ref_data('model_z', model.nstates, model.ndof)

    assert np.allclose(H, H_ref)
    assert np.allclose(force, force_ref)
    assert np.allclose(dc, dc_ref)


@pytest.mark.parametrize("name", sorted(mudslide.models.scattering_models))
def test_dV_matches_finite_difference(name):
    """dV should be the derivative of V for every registered model"""
    model = mudslide.models.scattering_models[name]()
    X = np.random.default_rng(7).normal(0.3, 0.5, model.ndof)
    h = 1e-5

    for i in range(model.ndof):
        dx = np.zeros(model.ndof)
        dx[i] = h
        numerical = (model.V(X + dx) - model.V(X - dx)) / (2.0 * h)
        np.testing.assert_allclose(model.dV(X)[i], numerical, atol=1e-7)


@pytest.mark.parametrize("name", sorted(mudslide.models.scattering_models))
def test_force_matrix_from_couplings(name):
    """A model that does not store its force matrix gets it from its forces and couplings"""
    model = mudslide.models.scattering_models[name]()
    model.compute(np.full(model.ndof, 0.3))
    stored = model.force_matrix

    del model._force_matrix
    np.testing.assert_allclose(model.force_matrix, stored, rtol=0.0, atol=1e-14)
