QM/MM NAMD using Turbomole and OpenMM
=====================================

This section briefly describes how to run nonadiabatic molecular dynamics
(NAMD) simulations with mudslide using a QM/MM setup where
Turbomole provides the QM engine and OpenMM provides the MM engine.

Working examples are in ``examples/qmmm_h2o_ground`` (ground state single point and
dynamics) and ``examples/qmmm_h2o_fssh`` (surface hopping).

This page is assuming you are already somewhat familiar with the
python interface of OpenMM.

Setup Turbomole
---------------
Just like for a regular ``TMModel`` setup, start by preparing a
Turbomole run in a directory and then

.. code-block:: bash

    cd /path/to/turbomole/directory

Prepare PDB files
-----------------
Prepare PDB files for **the QM system** and for the **MM system**.
The PDB file for the QM system will be used to extract
the topology which will be used in OpenMM (the position will be ignored).
The force constants
in the QM region will not be used, but the topology is still
needed to define nonbonded interaction parameters.

Run Simulation
------------------
Next, you will set up a python script that will create
a ``TMModel`` object, an ``OpenMM`` object, and then combine
them to make a ``QMMM`` object.

.. code-block:: python

    import mudslide
    import openmm
    import openmm.app

    qm = mudslide.models.TMModel(states=[0, 1]) # run using ground and first excited states
    pdb_qm = openmm.app.PDBFile('qm.pdb') # read topology from qm.pdb

    pdb_mm = openmm.app.PDBFile('mm.pdb') # read topology from mm.pdb

    # use modeller to combine topologies and positions
    modeller = openmm.app.Modeller(pdb_qm.topology, pdb_qm.positions)
    modeller.add(pdb_mm.topology, pdb_mm.positions)

    ff = openmm.app.ForceField('amber14-all.xml', 'amber14/tip3pfb.xml') # load force field
    system = ff.createSystem(modeller.topology, nonbondedMethod=openmm.app.NoCutoff,
            constraints=None, rigidWater=False, removeCMMotion=False)
    mm = mudslide.models.OpenMM(modeller, ff, system)

    qmmm = mudslide.models.QMMM(qm, mm)
    positions = qmmm._position # QM positions from coord, MM positions from mm.pdb
    velocities = mudslide.math.boltzmann_velocities(qmmm.mass, temperature=300.0, coords=positions)

    log = mudslide.YAMLTrace() # log trajectory using YAML files
    traj = mudslide.SurfaceHoppingMD(qmmm, # run using QM/MM model
                                 positions, # start from these positions
                                 velocities, # use boltzmann velocities
                                 1, # start on 1st excited state
                                 tracer=log, # use yaml log
                                 dt=20, # 20 a.u. time step
                                 max_time=80, # run for 80 a.u.
                                 hopping_method="cumulative", # use cumulative hopping
                                 )
    results = traj.simulate()

Excited states
--------------
For surface hopping, the QM calculation must provide gradients and derivative couplings that
include the electrostatic embedding. Mudslide adds ``pcnac`` to ``$nacme`` in the Turbomole
control file, so ``egrad`` writes the state-specific gradients and the nonadiabatic coupling
vectors on the MM point charges (``exgradient`` and ``nacvector`` blocks in
``$point_charge_gradients``). This requires a version of Turbomole with point charge
couplings in ``egrad``. The forces and couplings of the ``QMMM`` object are then the sum of the QM
part, the MM force field, and the point charge part, and each state has its own force on the MM
atoms. As a check, the forces and couplings summed over all atoms vanish.

Using the host installation
---------------------------
To use a Turbomole installation on the host rather than a command prefix (for example from
the config file), set ``TURBODIR`` and put ``$TURBODIR/scripts`` and the binaries on ``PATH``, and
set an empty prefix so that the config file is ignored:

.. code-block:: bash

    export MUDSLIDE_TURBOMOLE_PREFIX=

Solvated droplets
-----------------

``mudslide.solvate`` has helpers for putting a QM molecule in a droplet of MM solvent
(distances are in angstrom):

* ``solvate_sphere(modeller, radius, center, solvent="water")`` appends whole solvent
  molecules to a ``Modeller`` that holds the QM molecule, filling a sphere. The packaged
  ``"water"`` is a periodic box of equilibrated water; the path to a PDB of another solvent box
  (with a ``CRYST1`` record, one residue per molecule) works the same way.
* ``select_shell(modeller, center, inner_radius, first_residue=1)`` returns the atoms in the
  outer solvent layer.
* ``add_position_restraints(system, positions, atoms, k)`` tethers those atoms with harmonic
  restraints, which keeps a droplet in vacuum together. ``QMMM`` accepts such restraints on MM
  atoms, but not on QM atoms.

Because the restraints are external forces, the center of mass motion and angular momentum
of the droplet are not conserved, and should not be removed. See ``examples/qmmm_uracil_droplet``
for a complete script, including a short equilibration of the solvent.

``QMMM`` always takes the positions of the QM atoms from the Turbomole ``coord`` file, whatever
they are in the MM model. If you equilibrate the solvent with OpenMM first, freeze the QM atoms
at the geometry in ``coord`` (for example by setting their masses to zero in a copy of the
``System``). Otherwise the solvent settles around a different geometry, and can end up too close
to the QM atoms.

Thermostat
----------

In adiabatic dynamics, the Nose-Hoover chain thermostat can act on some of the atoms only. For
example, to thermostat the solvent but not the QM molecule:

.. code-block:: python

    nqm = 3 # number of QM atoms
    natoms = qmmm.ndof // 3
    traj = mudslide.AdiabaticMD(qmmm,
                                positions,
                                velocities,
                                propagator={
                                    "type": "nhc",
                                    "temperature": 300,
                                    "atoms": range(nqm, natoms)
                                },
                                tracer=mudslide.YAMLTrace(),
                                dt=20,
                                max_time=80)
    results = traj.simulate()

Without ``atoms``, the thermostat acts on all atoms.

Writing XYZ files
-----------------

``mudslide.io.write_trajectory_xyz`` writes a trajectory to an XYZ file, and ``atoms`` selects
which atoms to write, such as only the QM region:

.. code-block:: python

    mudslide.io.write_trajectory_xyz(qmmm, results, "all.xyz")
    mudslide.io.write_trajectory_xyz(qmmm, results, "qm.xyz", atoms=range(nqm))

The comment line of each frame has the total energy in Hartree and the time in atomic units, as
``energy = -76.0060118151; t = 80``. Older versions of mudslide wrote ``E=-76.006; t=80``, so
scripts that read the comment line need to be updated.

Limitations
-----------

* QM region and MM region must not be bonded at all (i.e., MM should probably only be solvent)

* ``QMMM.clone()`` creates a new Turbomole work directory and a new OpenMM context for the
  copy. It is not safe to call from several threads at once, because the work directory name is
  chosen by looking for an unused name before the directory is created.

* The MM force field is still used between the QM and MM regions for the Lennard-Jones
  interaction. The QM atoms keep their van der Waals parameters, but have no charge and no
  bonded terms in the MM model.

* Use a fine enough integration grid for excited states (``gridsize 4`` with
  ``weight derivatives`` under ``$dft``). With a coarse m-grid such as ``m3`` the TDDFT gradient is inconsistent with the
  energy by about 1e-3 Eh/bohr, and energy is not conserved well in dynamics.
