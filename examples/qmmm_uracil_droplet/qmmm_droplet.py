import mudslide
import mudslide.solvate
from mudslide.units import *

import numpy as np
import openmm
import openmm.app
import openmm.unit as unit

# geometry of the droplet (angstrom)
RADIUS = 17.0  # radius of the water sphere around the QM molecule
SHELL = 3.0  # thickness of the outer layer that is held in place
K_RESTRAINT = 5000.0  # kJ/mol/nm^2, force constant holding the outer layer
NQM = 12  # number of QM atoms (uracil)


def equilibrate(modeller, system, qm_atoms, temperature=300.0, nsteps=4000, dt=0.5):
    """Relax the solvent around the QM molecule with the force field alone

    The QM molecule is frozen at its starting geometry (on a copy of the system), so the
    solvent adapts to the geometry that the QM/MM calculation will start from. Restraints are
    not enough for this: uracil.xml has no bonded force constants, so the solvent would pull
    the molecule out of shape, and QMMM then puts it back at the geometry in `coord`, possibly
    on top of a water. The outer layer is already held by the permanent restraints in
    `system`. Returns new positions.
    """
    equil = openmm.XmlSerializer.deserialize(openmm.XmlSerializer.serialize(system))
    for i in qm_atoms:
        equil.setParticleMass(i, 0.0)  # OpenMM does not move particles without mass

    integrator = openmm.LangevinMiddleIntegrator(temperature * unit.kelvin,
                                                 10.0 / unit.picosecond,
                                                 dt * unit.femtosecond)
    integrator.setRandomNumberSeed(1234)
    sim = openmm.app.Simulation(modeller.topology, equil, integrator)
    sim.context.setPositions(modeller.positions)
    sim.minimizeEnergy()
    sim.context.setVelocitiesToTemperature(temperature * unit.kelvin, 1234)
    sim.step(nsteps)
    return sim.context.getState(getPositions=True).getPositions()


if __name__ == "__main__":
    mudslide.print_header()

    # QM region: uracil treated with Turbomole (inputs in control, coord, ...)
    qm = mudslide.models.TMModel(states=[0])

    # Start from the QM molecule alone. The QM atoms must come first and are described in
    # the same order as in the Turbomole coord file.
    pdb_qm = openmm.app.PDBFile('uracil.pdb')
    modeller = openmm.app.Modeller(pdb_qm.topology, pdb_qm.positions)
    center = np.array(pdb_qm.positions.value_in_unit(unit.angstrom)).mean(axis=0)

    # fill a sphere with water. solvent="water" is a periodic box of water distributed with
    # mudslide, and the path to a PDB of another solvent box can be given instead.
    nsolvent = mudslide.solvate.solvate_sphere(modeller, RADIUS, center=center, solvent="water")
    print(f"Added {nsolvent} solvent molecules")

    # the outermost layer is tethered to its starting positions to keep the droplet together
    shell = mudslide.solvate.select_shell(modeller,
                                          center,
                                          inner_radius=RADIUS - SHELL,
                                          first_residue=1)
    print(f"Restraining {len(shell) // 3} of {nsolvent} solvent molecules")

    # uracil.xml has the Lennard-Jones parameters (and, for the equilibration, charges) of
    # the QM molecule. QM/MM removes its charges and bonded terms from the MM model.
    ff = openmm.app.ForceField('amber14-all.xml', 'amber14/tip3pfb.xml', 'uracil.xml')
    system = ff.createSystem(modeller.topology,
                             nonbondedMethod=openmm.app.NoCutoff,
                             constraints=None,
                             rigidWater=False,
                             removeCMMotion=False)
    mudslide.solvate.add_position_restraints(system, modeller.positions, shell, K_RESTRAINT)

    # equilibrate the solvent with the force field, then start QM/MM from there
    modeller.positions = equilibrate(modeller, system, qm_atoms=list(range(NQM)))
    mm = mudslide.models.OpenMM(modeller, ff, system)

    model = mudslide.models.QMMM(qm, mm)
    X = model._position

    # single point: energy and forces on the QM atoms
    model.compute(X)
    print(f"QM/MM energy: {model.hamiltonian[0, 0]:.8f} Eh")
    print("Force on QM atoms (Eh/bohr):")
    print(model.force(0)[:3 * NQM].reshape(-1, 3))

    # short Born-Oppenheimer dynamics at 300 K. Center of mass and angular momentum are not
    # removed because the restraints on the outer layer exert external forces.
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
                                max_steps=20)

    results = traj.simulate()

    with open('qmmm_egylog.txt', 'w') as f:
        results.print_egylog(file=f)

    # the whole droplet, and just the QM region
    mudslide.io.write_trajectory_xyz(model, results, 'qmmm_trajectory.xyz')
    mudslide.io.write_trajectory_xyz(model,
                                     results,
                                     'qmmm_trajectory_qm.xyz',
                                     atoms=range(NQM))
