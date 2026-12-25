# -*- coding: utf-8 -*-
"""Math helper functions for molecular dynamics simulations."""

from __future__ import annotations

from collections import deque
import warnings
import numpy as np
from numpy.typing import ArrayLike

from .exceptions import ConfigurationError
from .util import remove_center_of_mass_motion, remove_angular_momentum

from .constants import boltzmann


def poisson_prob_scale(x: np.ndarray) -> np.ndarray:
    """Compute (1 - exp(-x))/x for scaling Poisson probabilities.

    Parameters
    ----------
    x : np.ndarray
        Input array of values.

    Returns
    -------
    ArrayLike
        The computed value (1 - exp(-x))/x. For small values of x (< 1e-3),
        uses a Taylor series expansion for numerical stability.
    """
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore')
        out = np.where(
            np.absolute(x) < 1e-3, 1 - x / 2 + x**2 / 6 - x**3 / 24,
            -np.expm1(-x) / x)
    return out


def boltzmann_velocities(mass: np.ndarray,
                         temperature: float,
                         remove_translation: bool = True,
                         coords: np.ndarray | None = None,
                         remove_rotation: bool | None = None,
                         scale: bool = True,
                         seed: int | None = None) -> np.ndarray:
    """Generate random velocities according to the Boltzmann distribution.

    Parameters
    ----------
    mass : np.ndarray
        Array of particle masses.
    temperature : float
        Target temperature for the velocity distribution.
    remove_translation : bool, optional
        Whether to remove center of mass translation from velocities.
        Default is True.
    coords : np.ndarray or None, optional
        Array of particle coordinates. Required if removing rotation.
        Default is None.
    remove_rotation : bool or None, optional
        Whether to remove overall rotation from velocities.
        Requires coords is provided.
        If None, rotation removal is performed if coords are provided.
        Default is None.
    scale : bool, optional
        Whether to scale velocities to match the target temperature.
        Default is True.
    seed : int or None, optional
        Random seed for reproducibility. Default is None.

    Returns
    -------
    ArrayLike
        Array of velocities following the Boltzmann distribution.
    """
    rng = np.random.default_rng(seed)
    kt = boltzmann * temperature
    sigma = np.sqrt(kt * mass)
    p = rng.normal(0.0, sigma)

    if remove_rotation is None:
        remove_rotation = coords is not None
    elif remove_rotation and coords is None:
        raise ConfigurationError("Coordinates must be provided to remove rotation.")

    if remove_translation:
        v = p / mass
        v3 = v.reshape((-1, 3))
        M = mass.reshape((-1, 3))[:, 0]  # pylint: disable=invalid-name

        v3_com = remove_center_of_mass_motion(v3, M)
        v = v3_com.reshape(mass.shape)
        p = v * mass

    if remove_rotation:
        v3 = v.reshape((-1, 3))
        M = mass.reshape((-1, 3))[:, 0]
        assert coords is not None
        coords3 = coords.reshape((-1, 3))

        v3_am = remove_angular_momentum(v3, M, coords3)
        v = v3_am.reshape(mass.shape)
        p = v * mass

    if scale:
        avg_KE = 0.5 * np.sum(p**2 / mass) / mass.size  # pylint: disable=invalid-name
        kbT2 = 0.5 * kt  # pylint: disable=invalid-name
        scal = np.sqrt(kbT2 / avg_KE)
        p *= scal

    v = p / mass

    return v


def state_signs_from_couplings(
        previous: np.ndarray,
        current: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Find the relative signs between two sets of electronic states at the same geometry.

    Electronic states are only defined up to a sign, and :math:`d_{ij}` changes sign with
    either state. Comparing derivative couplings thus gives the relative signs of all
    states that are coupled, directly or through other states. The strongest couplings are
    used first, because their signs are the most reliable.

    Parameters
    ----------
    previous : np.ndarray
        Derivative couplings of the original states, shape (nstates, nstates, ndof).
    current : np.ndarray
        Derivative couplings of the new states, shape (nstates, nstates, ndof).

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        Sign of each new state with respect to the original one, and a label for each state.
        Relative signs are only known between states with the same label.
    """
    nstates = previous.shape[0]
    signs = np.ones(nstates)
    groups = np.arange(nstates)

    pairs = []
    for i in range(nstates):
        for j in range(i):
            scale = max(np.max(np.abs(previous[i, j])),
                        np.max(np.abs(current[i, j])))
            if scale == 0.0:
                continue
            # scale before taking norms, since weak couplings would underflow
            old, new = previous[i, j] / scale, current[i, j] / scale
            same, flipped = np.linalg.norm(new - old), np.linalg.norm(new + old)
            # couplings that do not match either way (e.g., noise) say nothing about the sign
            if min(same, flipped) < 0.5 * np.linalg.norm(old):
                pairs.append((scale, i, j, 1.0 if same < flipped else -1.0))

    for _, i, j, relative_sign in sorted(pairs, reverse=True):
        if groups[i] == groups[j]:
            continue
        members = groups == groups[j]
        signs[members] *= signs[i] * signs[j] * relative_sign
        groups[members] = groups[i]

    # the overall sign of each group is arbitrary, so leave its first state alone
    for label in np.unique(groups):
        members = groups == label
        signs[members] *= signs[members][0]

    return signs, groups


class RollingAverage:
    """Compute a rolling average of a series of values.

    This class maintains a fixed-size window of values and computes their
    average. When the window is full, adding a new value automatically
    removes the oldest value.

    Parameters
    ----------
    window_size : int, optional
        The number of values to include in the rolling average.
        Default is 50.

    Attributes
    ----------
    window_size : int
        The maximum number of values in the window.
    values : deque
        The collection of values in the current window.
    sum : float
        The current sum of all values in the window.
    """

    def __init__(self, window_size: int = 50) -> None:
        """Initialize the RollingAverage calculator.

        Parameters
        ----------
        window_size : int, optional
            The number of values to include in the rolling average.
            Default is 50.
        """
        self.window_size = window_size
        self.values: deque[float] = deque(maxlen=window_size)
        self.sum = 0.0

    def insert(self, value: float) -> None:
        """Add a new value to the rolling average.

        If the window is full, the oldest value is automatically removed.

        Parameters
        ----------
        value : float
            The new value to add to the rolling average.
        """
        # If window is full, subtract the oldest value from sum
        if len(self.values) == self.window_size:
            self.sum -= self.values[0]

        # Add new value
        self.values.append(value)
        self.sum += value

    def get_average(self) -> float:
        """Calculate and return the current rolling average.

        Returns
        -------
        float
            The current rolling average, or 0.0 if no values have been added.
        """
        if not self.values:
            return 0.0
        return self.sum / len(self.values)

    def __len__(self) -> int:
        """Return the current number of values in the window.

        Returns
        -------
        int
            The number of values currently in the window.
        """
        return len(self.values)
