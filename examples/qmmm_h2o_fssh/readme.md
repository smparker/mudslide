# QM/MM surface hopping with Turbomole and OpenMM

The same system as `../qmmm_h2o_ground` (a QM water in five MM waters), now with two
electronic states (S0 and S1, TDDFT in the Tamm-Dancoff approximation) in the QM region.
`qmmm_fssh.py` runs 10 steps of fewest-switches surface hopping starting on S1.

The excited states are requested in the Turbomole `control` file (`$scfinstab ciss`,
`$soes all 1`). Mudslide adds `pcnac` to `$nacme`, so Turbomole also returns the nonadiabatic
couplings on the MM point charges, and the state-specific gradients on them. The QM/MM forces
on the MM atoms therefore depend on the electronic state, and the derivative couplings include
the MM atoms.

For more than one excited state, add `$nacme response` to `control` (mudslide changes it to
`pseudo` with `do_etf`) and list all states, e.g. `TMModel(states=[0, 1, 2])` with
`$soes all 2`.

## Requirements

See `../qmmm_h2o_ground/readme.md`. A Turbomole version with point charge couplings in
`egrad` is needed.

## Run

    python qmmm_fssh.py

Output: `qmmm_egylog.txt` (energies, populations, active state), `qmmm_trajectory.xyz` and the
YAML trace `traj-0.yaml`.
