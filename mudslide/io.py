# -*- coding: utf-8 -*-
"""Util functions"""

from __future__ import annotations

from typing import Any, List, Optional, Sequence, TextIO, TYPE_CHECKING

from .constants import bohr_to_angstrom

if TYPE_CHECKING:
    from .models.electronics import ElectronicModel_


def write_xyz(coords: Any,
              atom_types: List[str],
              file: TextIO,
              comment: str = "") -> None:
    """Write coordinates to open file handle in XYZ format"""
    file.write(f"{len(coords)}\n")
    file.write(f"{comment}\n")
    # convert coords to Angstrom
    acoords = coords * bohr_to_angstrom
    for atom, coord in zip(atom_types, acoords):
        atom = atom.capitalize()
        file.write(
            f"{atom:3s} {coord[0]:20.12f} {coord[1]:20.12f} {coord[2]:20.12f}\n"
        )


def write_trajectory_xyz(model: ElectronicModel_,
                         trace: Any,
                         filename: str,
                         every: int = 1,
                         atoms: Optional[Sequence[int]] = None) -> None:
    """Write trajectory to XYZ file

    The comment line of each frame is "energy = <energy in Hartree>; t = <time>".

    Args:
        model: model that produced the trace (for the atom types)
        trace: trajectory trace
        filename: output file
        every: write every this many frames
        atoms: indices of the atoms to write, default all (e.g. ``range(12)`` for just the
            QM region of a QM/MM model)
    """
    natom, nd = model.dimensionality
    with open(filename, "w", encoding='utf-8') as file:
        for i, frame in enumerate(trace):
            if i % every != 0:
                continue
            # "energy = <value>" in the comment line is understood by viewers such as xap
            desc = f"energy = {frame['energy']:.10f}; t = {frame['time']:g}"
            coords = frame["position"].reshape(natom, nd)
            atom_types = model.atom_types if model.atom_types is not None else [
                "X"
            ] * natom
            if atoms is not None:
                coords = coords[list(atoms)]
                atom_types = [atom_types[i] for i in atoms]
            write_xyz(coords, atom_types, file, comment=desc)
