# Ground-state QM/MM with Turbomole and OpenMM

A water molecule treated with Turbomole (DFT, PBE/def2-SVP) embedded in five MM waters
described by the Amber14 TIP3P-FB force field in OpenMM. `qmmm_ground.py` computes a QM/MM
single point and then runs 20 steps of Born-Oppenheimer dynamics at 300 K.

The QM atoms must be the first atoms of the MM system, in the same order as the Turbomole
`coord` file. Interactions between the QM and MM regions are electrostatic (the MM charges
are given to Turbomole as point charges) plus Lennard-Jones from OpenMM.

## Requirements

- the `openmm` Python package
- a Turbomole installation, either on the host (`TURBODIR` set and `$TURBODIR/scripts` and the
  binaries on `PATH`) or through a command prefix, see the Turbomole section of the docs.

To use the host installation even if a docker `command_prefix` is set in the mudslide config
file, set an empty prefix:

    export MUDSLIDE_TURBOMOLE_PREFIX=

## Run

    python qmmm_ground.py

Output: `qmmm_egylog.txt` (energies and temperature), `qmmm_trajectory.xyz`, and the YAML
trace `traj-0.yaml`. Turbomole runs in `run_turbomole-0/`.
