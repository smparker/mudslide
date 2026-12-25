# -*- coding: utf-8 -*-
"""yucca interface for mudslide

yucca is a quantum chemistry program with a Python module of the same name, which computes the
states of a molecule in this process. The module is loaded when the first model is made.
"""

from __future__ import annotations

from contextlib import contextmanager
import copy as cp
from pathlib import Path
from typing import Any, Iterator

import numpy as np

from ..constants import amu_to_au
from ..exceptions import ConfigurationError, ConvergenceError
from ..periodic_table import masses
from ..util import find_unique_name
from .electronics import ElectronicModel_


def _load_yucca() -> Any:
    """Import yucca's Python module"""
    try:
        import yucca  # pylint: disable=import-outside-toplevel
    except ImportError as exc:
        raise ConfigurationError(
            "YuccaModel requires the Python module of yucca. Build yucca with "
            "-DYUCCA_ENABLE_PYTHON=ON and add the folder of the module to PYTHONPATH."
        ) from exc
    return yucca


@contextmanager
def _convergence_errors(output: Path) -> Iterator[None]:
    """Raise yucca's ConvergenceError as mudslide's, with the name of the output file"""
    try:
        yield
    except _load_yucca().ConvergenceError as exc:
        raise ConvergenceError(f"{exc} (output of yucca: {output})") from exc


class YuccaModel(ElectronicModel_):
    """Electronic states, forces and derivative couplings from yucca

    The ``pes:`` block of a yucca input names the states of the model and the calculations that
    give them. The signs of the states are continuous along a trajectory, and each step starts
    from the orbitals of the steps before.

    What a step needs from the steps before travels with its electronics, not with the model, so
    any number of trajectories can use one model, in any order. Each model writes yucca's output
    to a work directory of its own, ``run_yucca-0``, ``run_yucca-1``, ... Trajectories that run
    at the same time in several processes each need a model of their own.

    Parameters
    ----------
    input_file : str or Path
        Input of yucca with a ``pes:`` block. The initial position is that of its molecule.
    threads : int, optional
        Threads that yucca uses in this process, the same for all models in it. By default the
        environment variable YUCCA_NUM_THREADS or, without it, all cores.
    run_dir : str, optional
        Where the work directory goes, by default the current directory
    workdir_stem : str, optional
        Name of the work directories, before their numbers
    keep_output : int, optional
        Which outputs of yucca to keep in the work directory: 0, the default, for the last one
        only, as ``yucca.last``; -1 for all of them, as ``yucca.1``, ``yucca.2``, ...; N for the
        last N of these.
    checkpoint_every : int, optional
        How often to write ``checkpoint.yml`` to the work directory, for a restart: at every step
        by default; N for the first step and then every Nth; 0 for never
    restart_from : str or Path, optional
        The ``checkpoint.yml`` of an earlier run, whose trajectory goes on with this model: its
        first step takes over the signs of the states from there. Without it, the first step takes
        them from the geometry of the input.

    Attributes
    ----------
    step_overlap : np.ndarray or None
        Overlaps of the states of the step before (rows) with those of this step (columns). None
        before the first step, and for methods that do not compare their states.
    """

    def __init__(self,
                 input_file: str | Path,
                 threads: int | None = None,
                 run_dir: str = ".",
                 workdir_stem: str = "run_yucca",
                 keep_output: int = 0,
                 checkpoint_every: int = 1,
                 restart_from: str | Path | None = None) -> None:
        yucca = _load_yucca()
        if restart_from is not None and not Path(restart_from).is_file():
            raise FileNotFoundError(f"There is no checkpoint {restart_from}")
        self.run_dir = run_dir
        self.workdir_stem = workdir_stem
        self.keep_output = keep_output
        self.checkpoint_every = checkpoint_every
        self.workdir = self._new_workdir()

        output = self.workdir / "yucca.reference"
        with _convergence_errors(output):
            self._pes = yucca.PotentialEnergySurface(input_file,
                                                     threads=threads,
                                                     output=output)
        checkpoint = None
        if restart_from is not None:
            checkpoint = self._pes.restore(restart_from,
                                           output=self.workdir /
                                           "yucca.restored")

        elements = self._pes.elements
        super().__init__(representation="adiabatic",
                         nstates=self._pes.nstates,
                         ndims=3,
                         nparticles=self._pes.natoms,
                         atom_types=elements,
                         reference=checkpoint)
        self.mass = np.repeat([masses[e] for e in elements], 3) * amu_to_au
        self._position = (checkpoint or self._pes.reference).positions
        self.energies = np.zeros(self.nstates)
        self.step_overlap: np.ndarray | None = None

    def _new_workdir(self) -> Path:
        """Make the work directory with the next free number"""
        while True:
            name = find_unique_name(self.workdir_stem,
                                    self.run_dir,
                                    always_enumerate=True)
            workdir = Path(self.run_dir).resolve() / name
            try:
                workdir.mkdir(parents=True)
                return workdir
            except FileExistsError:
                pass  # another process made it first

    def compute(self,
                X: np.ndarray,
                couplings: Any = None,
                gradients: Any = None,
                reference: Any = None) -> None:
        """Compute the states at a new position

        Parameters
        ----------
        X : np.ndarray
            Position at which to compute properties
        couplings : list of tuple(int, int) or None, optional
            Which coupling pairs to compute. None means all.
        gradients : list of int or None, optional
            Which state forces to compute. None means all.
        reference : yucca.PESPoint, optional
            The step before. Without it, this is the first step of a trajectory.
        """
        if couplings is None:
            couplings = [(i, j) for i in range(self.nstates) for j in range(i)]
        if gradients is None:
            gradients = range(self.nstates)

        output = self.workdir / "yucca.current"
        with _convergence_errors(output):
            point = self._pes.compute(X,
                                      gradients=list(gradients),
                                      couplings=list(couplings),
                                      previous=reference,
                                      output=output)
        self._use(point)
        self._save_checkpoint()

    def compute_additional(self,
                           couplings: Any = None,
                           gradients: Any = None) -> None:
        """Compute additional gradients/couplings at the current position

        Parameters
        ----------
        couplings : list of tuple(int, int) or None, optional
            Coupling pairs to compute. None means all.
        gradients : list of int or None, optional
            State indices whose forces are needed. None means all.
        """
        needed_g = self._needed_gradients(gradients)
        needed_c = self._needed_couplings(couplings)
        if not needed_g and not needed_c:
            return

        output = self.workdir / "yucca.current"
        with _convergence_errors(output):
            point = self._pes.add(self._reference,
                                  gradients=needed_g,
                                  couplings=needed_c,
                                  output=output)
        self._use(point)

    def _use(self, point: Any) -> None:
        """Take the results of a yucca.PESPoint, whose calculation has just finished

        All arrays are new, because copies of this model may share the ones it has.
        """
        self._rename_output()
        self._reference = point
        self._position = point.positions
        self.energies = point.energies
        self._hamiltonian = np.diag(self.energies)
        self._force = 0.0 - point.gradients  # 0.0, not -0.0, for states without one
        self._forces_available = point.gradients_available
        self._derivative_coupling = point.couplings
        self._derivative_couplings_available = point.couplings_available
        self.step_overlap = point.step_overlap

    def _save_checkpoint(self) -> None:
        """Write checkpoint.yml, if there is none yet or as often as checkpoint_every says

        yucca writes it while the trajectory goes on. If it cannot, the next checkpoint raises the
        error.
        """
        checkpoint = self.workdir / "checkpoint.yml"
        every = self.checkpoint_every
        if every > 0 and (self._reference.step % every == 0 or
                          not checkpoint.exists()):
            self._reference.save(checkpoint, background=True)

    def _rename_output(self) -> None:
        """Rename yucca.current, and remove older outputs, as keep_output says"""
        output = self.workdir / "yucca.current"
        if self.keep_output == 0:
            output.replace(self.workdir / "yucca.last")
            return

        suffixes = [f.suffix[1:] for f in self.workdir.glob("yucca.*")]
        numbers = sorted(int(s) for s in suffixes if s.isdigit())
        numbers.append(numbers[-1] + 1 if numbers else 1)
        output.replace(self.workdir / f"yucca.{numbers[-1]}")
        if self.keep_output > 0:
            for n in numbers[:-self.keep_output]:
                (self.workdir / f"yucca.{n}").unlink()

    def clone(self) -> YuccaModel:
        """Copy the model and give the copy its own work directory

        The copy shares the surface, which never changes. A deep copy keeps the work directory.
        """
        out = cp.deepcopy(self)
        out.workdir = self._new_workdir()
        return out

    def as_dict(self) -> dict[str, Any]:
        """Return a dictionary representation of the model

        ``record`` says how yucca computed the step, and how its states continue those of the
        step before: ``step``, ``starts``, ``states`` and ``warnings``.
        """
        out = super().as_dict()
        out["record"] = self._reference.record
        return out
