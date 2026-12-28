#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Unit testing for YAML logs, which use libyaml if it is available"""

import io

import numpy as np
import pytest
import yaml

import mudslide
from mudslide.tracer import _sanitize_for_yaml
from mudslide.yaml_format import (CompactSafeDumper, _compact_represent_list, safe_load)


class PythonDumper(yaml.SafeDumper):
    """Same as CompactSafeDumper, but never uses libyaml"""


PythonDumper.add_representer(list, _compact_represent_list(yaml.SafeDumper.represent_list))


@pytest.fixture(name="log", scope="module")
def fixture_log():
    """Snapshots and events from an A-FSSH trajectory, and some unusual values"""
    traj = mudslide.AugmentedFSSH(mudslide.models.TullyDualAvoidedCrossing(), [-4.0], [0.01], 0,
                                  dt=20.0, max_steps=40, seed_sequence=1, report_file=None)
    trace = traj.simulate()
    unusual = {"none": None, "flag": True, "text": "a: 'b' #c", "long": "word " * 40,
               "unicode": "Schrödinger", "empty": [], "small": [1e-300, -0.0, 1e22],
               "special": [float("inf"), float("-inf")], "numpy": np.arange(3) * 0.1}
    return _sanitize_for_yaml(trace.data + trace.hops + [unusual])


def test_same_text_without_libyaml(log):
    """Logs do not depend on whether libyaml is available"""
    text, ref = (yaml.dump(log, Dumper=d, default_flow_style=False)
                 for d in (CompactSafeDumper, PythonDumper))
    assert text == ref


def test_roundtrip(log):
    """Loading gives back the same data, like yaml.safe_load"""
    text = yaml.dump(log, Dumper=CompactSafeDumper, default_flow_style=False)
    assert safe_load(io.StringIO(text)) == log
    assert yaml.safe_load(text) == log


def test_safe_load_is_safe():
    """Tags that create Python objects are refused"""
    with pytest.raises(yaml.YAMLError):
        safe_load("!!python/object/apply:os.getcwd []")
