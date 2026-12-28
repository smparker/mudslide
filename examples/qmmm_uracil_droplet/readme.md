# QM/MM uracil in a water droplet

Uracil treated with Turbomole (DFT, PBE-D3/def2-SVP) at the center of a sphere of MM water
(Amber14 TIP3P-FB in OpenMM). `qmmm_droplet.py`

1. adds water around the QM molecule to fill a sphere of radius 17 Å
   (`mudslide.solvate.solvate_sphere`),
2. holds the outermost 3 Å of solvent in place with harmonic restraints, which keeps the droplet
   together without periodic boundary conditions (`select_shell`, `add_position_restraints`),
3. equilibrates the solvent at 300 K with the force field alone, with the QM molecule frozen at
   the geometry in `coord`,
4. computes a QM/MM single point, and
5. runs 20 steps of Born-Oppenheimer dynamics at 300 K.

The sphere radius, the thickness of the restrained layer, and the restraint force constant are
set at the top of the script. Center of mass motion and angular momentum are not removed,
because the restraints exert external forces on the droplet. With 686 waters (2058 point
charges), a dynamics step takes about 10 seconds on one core.

## Input files

- `coord`, `control`, `basis`, `auxbasis`, `mos`: Turbomole inputs. The geometry is uracil
  optimized with PBE-D3/def2-SVP (started from an Open Babel structure).
- `uracil.pdb`: the same geometry as the QM region of the MM model. Atom names are the atom
  numbers of `coord`.
- `uracil.xml`: OpenMM force field for the QM molecule, needed only to build the MM model.
  QM/MM removes the charges and bonded terms of the QM atoms, so what matters is the
  Lennard-Jones part (standard Amber parameters for amide N, carbonyl C and O, and H). The
  charges (an ESP fit to the PBE/def2-SVP density, `$esp_fit kollman`) only affect the
  equilibration of the solvent. The bonded force constants are zero.

To use a different QM molecule, replace these files, change `NQM`, and write a force field XML
with Lennard-Jones parameters for its atoms. The QM atoms must be first and in the same order
in `coord` and the PDB.

## Other solvents

`solvent="water"` selects a periodic box of equilibrated water that is distributed with
mudslide (`mudslide/data/water_box.pdb`). To use another solvent, pass the path to a PDB of a
periodic box of that solvent (it needs a `CRYST1` record and one residue per molecule) and use a
force field that has parameters for it.

## Requirements

- the `openmm` Python package
- a Turbomole installation, either on the host (`TURBODIR` set and `$TURBODIR/scripts` and the
  binaries on `PATH`) or through a command prefix, see the Turbomole section of the docs.

To use the host installation even if a docker `command_prefix` is set in the mudslide config
file, set an empty prefix:

    export MUDSLIDE_TURBOMOLE_PREFIX=

## Run

    python qmmm_droplet.py

Output: `qmmm_egylog.txt` (energies and temperature), `qmmm_trajectory.xyz` (the whole droplet), `qmmm_trajectory_qm.xyz` (only the QM atoms), and the YAML
trace `traj-0.yaml`. Turbomole runs in `run_turbomole-0/`.
