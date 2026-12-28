Molecular Mechanics using OpenMM
================================

This section briefly describes how to run molecular mechanics
simulations with mudslide using OpenMM as the engine.

.. warning::
   This interface only exists to support QM/MM simulations.
   If you want to run normal molecular mechanics simulations,
   then it would be much smarter to use OpenMM directly.

OpenMM Required
---------------
OpenMM needs to be available for this interface to work.
It is not installed along with mudslide, so you will need to
install it yourself, with ``pip install openmm`` or through conda.

Load OpenMM class
------------------
Next, you will set up a python script that will create an OpenMM model
and run the simulation. An example script is shown below:

.. code-block:: python

    import mudslide
    import openmm
    import openmm.app

    pdb = openmm.app.PDBFile("h2o5.pdb")
    ff = openmm.app.ForceField('amber14-all.xml', 'amber14/tip3pfb.xml')
    system = ff.createSystem(pdb.topology,
                             nonbondedMethod=openmm.app.NoCutoff,
                             constraints=None,
                             rigidWater=False)
    mm = mudslide.models.OpenMM(pdb, ff, system)
    positions = mm._position # positions from h2o5.pdb
    velocities = mudslide.math.boltzmann_velocities(mm.mass, 300)

    log = mudslide.YAMLTrace() # log trajectory using YAML files
    traj = mudslide.AdiabaticMD(mm, # run using OpenMM model
                                positions, # start from these positions
                                velocities, # use boltzmann velocities
                                tracer=log, # use yaml log
                                dt=20, # 20 a.u. time step
                                max_time=80, # run for 80 a.u.
                               )
    results = traj.simulate()


Advice
------

Only use this class for debugging QM/MM calculations.
