import mudslide
from mudslide.units import *

import numpy as np
import openmm.app

if __name__ == "__main__":
    mudslide.print_header()

    # QM region: a single water treated with Turbomole (inputs in control, coord, ...)
    qm = mudslide.models.TMModel(states=[0])

    # MM region: five more waters treated with OpenMM. The QM atoms must come first
    # and are described in the same order as in the Turbomole coord file.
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

    # single point: energy and forces on all atoms (QM atoms first)
    model.compute(X)
    print(f"QM/MM energy: {model.hamiltonian[0, 0]:.8f} Eh")
    print("Force on QM atoms (Eh/bohr):")
    print(model.force(0)[:9].reshape(-1, 3))

    # short Born-Oppenheimer dynamics at 300 K
    velocities = mudslide.math.boltzmann_velocities(model.mass,
                                                    temperature=300.0,
                                                    coords=X,
                                                    seed=1234)

    traj = mudslide.AdiabaticMD(model,
                                X,
                                velocities,
                                propagator={
                                    "type": "nhc",
                                    "temperature": 300
                                },
                                tracer="yaml",
                                dt=0.5 * fs,
                                max_steps=20,
                                remove_com_every=1,
                                remove_angular_momentum_every=1)

    results = traj.simulate()

    with open('qmmm_egylog.txt', 'w') as f:
        results.print_egylog(file=f)

    mudslide.io.write_trajectory_xyz(model, results, 'qmmm_trajectory.xyz')
