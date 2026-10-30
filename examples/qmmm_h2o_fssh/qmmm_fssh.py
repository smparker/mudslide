import mudslide
from mudslide.units import *

import numpy as np
import openmm.app

if __name__ == "__main__":
    mudslide.print_header()

    # QM region: a single water with two states (S0 and S1) from TDDFT in the Tamm-Dancoff
    # approximation, set up in the Turbomole control file ($scfinstab ciss, $soes all 1).
    # Mudslide adds pcnac to $nacme so that Turbomole also returns the nonadiabatic
    # couplings on the MM point charges.
    qm = mudslide.models.TMModel(states=[0, 1])

    # MM region: five more waters treated with OpenMM, QM atoms first.
    pdb_qm = openmm.app.PDBFile('water_qm.pdb')
    modeller = openmm.app.Modeller(pdb_qm.topology, pdb_qm.positions)
    pdb_mm = openmm.app.PDBFile('water_five.pdb')
    modeller.add(pdb_mm.topology, pdb_mm.positions)

    ff = openmm.app.ForceField('amber14-all.xml', 'amber14/tip3pfb.xml')
    system = ff.createSystem(modeller.topology,
                             nonbondedMethod=openmm.app.NoCutoff,
                             constraints=None,
                             rigidWater=False,
                             removeCMMotion=False)
    mm = mudslide.models.OpenMM(modeller, ff, system)

    model = mudslide.models.QMMM(qm, mm)

    X = model._position
    velocities = mudslide.math.boltzmann_velocities(model.mass,
                                                    temperature=100.0,
                                                    coords=X,
                                                    seed=1234)

    # start on the excited state (index 1)
    traj = mudslide.SurfaceHoppingMD(model,
                                     X,
                                     velocities,
                                     1,
                                     tracer="yaml",
                                     dt=0.5 * fs,
                                     forced_hop_threshold=0.2 * eV,
                                     max_steps=10)

    results = traj.simulate()

    with open('qmmm_egylog.txt', 'w') as f:
        results.print_egylog(file=f)

    mudslide.io.write_trajectory_xyz(model, results, 'qmmm_trajectory.xyz')
