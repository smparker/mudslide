NAMD using yucca
================

This section describes how to run nonadiabatic molecular dynamics (NAMD)
with mudslide using yucca as a QM engine. yucca runs in the same process
as mudslide, through its Python module.

.. warning::
   This is a work in progress. Expect some kinks.

Build yucca's Python module
---------------------------
The module is not part of a default build of yucca. Configure yucca with
``-DYUCCA_ENABLE_PYTHON=ON``, using Python 3.12 or newer, as its building
guide describes. Then add the folder of the module to ``PYTHONPATH``:

.. code-block:: bash

    export PYTHONPATH=/path/to/yucca/build/python:$PYTHONPATH
    python -c "import yucca; print(yucca.__version__)"

Everything else in mudslide works without it.


Write an input for yucca
------------------------
The ``pes:`` block of a yucca input says which states mudslide gets, and
which calculations give them at each step. This one is for the ground state
and the first two excited singlets of water, using TDA:

.. code-block:: yaml

    pes:
      step: [scf, tda]
      states: [0, 1, 2]

    scf:
      method: scf
      molecule: water.xyz
      basis: def2-svp
      df-basis: def2-svp-jkfit
      dft:
        functional: pbe0

    tda:
      method: tda
      nstates: 4

State 0 is the ground state. The states of the model are numbered in the
order of the ``states`` list, so ``states: [1]`` gives a model with one
state, for adiabatic dynamics on S1. yucca finds ``water.xyz`` relative to
the directory in which Python runs.


Load YuccaModel class
---------------------
Next, set up a python script that creates a YuccaModel and runs the
simulation:

.. code-block:: python

    import mudslide

    model = mudslide.models.YuccaModel("water.yml")
    positions = model._position # start from the geometry in the input
    velocities = mudslide.math.boltzmann_velocities(model.mass, 300)

    log = mudslide.YAMLTrace() # log trajectory using YAML files
    traj = mudslide.SurfaceHoppingMD(model, # run using yucca model
                                     positions, # start at position from the input
                                     velocities, # use boltzmann velocities
                                     2, # start on 2nd excited state
                                     tracer=log, # use yaml log
                                     dt=10, # 10 a.u. time step
                                     max_steps=40)
    results = traj.simulate()

``examples/water_fssh_yucca`` has the files of a complete run.

yucca uses all cores unless the ``threads`` argument or the environment
variable ``YUCCA_NUM_THREADS`` says otherwise. The number is the same for
all models in one process.


Running many trajectories
-------------------------
The history of a trajectory (the orbitals that the next step starts from,
and the signs of the states) travels with its electronics, not with the
model. So one model can serve any number of trajectories in one process,
which is how ``BatchedTraj`` and even sampling use it.

To run trajectories at the same time, start several processes. Each makes
its own model, with its own work directory: ``run_yucca-0``,
``run_yucca-1``, and so on.


Restarting a trajectory
-----------------------
The model writes each step to ``checkpoint.yml`` in its work directory, over
the step before. This happens in the background, while the trajectory goes on.
With ``checkpoint_every=N`` the model writes only every Nth step, and with 0
none. A trajectory that was stopped, or whose job was killed, goes on from the
end of its trace with a model that reads the checkpoint:

.. code-block:: python

    import mudslide

    model = mudslide.models.YuccaModel(
        "water.yml", restart_from="run_yucca-0/checkpoint.yml")
    log = mudslide.load_log("traj-0.yaml")
    traj = mudslide.SurfaceHoppingMD.restart(model, log, max_steps=80)
    results = traj.simulate()

The positions, velocities, density matrix, active state and time step come
from the trace. Other options, such as ``forced_hop_threshold``, are not in
it and have to be given again. ``max_steps`` counts the steps before the
restart too.

The checkpoint is there for the signs of the states. They are arbitrary, but
the density matrix in the trace goes with those that the trajectory had. With
``restart_from``, the states take their signs from the checkpoint, and the
trajectory goes on as if it had not stopped. Without it, mudslide compares the
couplings at the restart with those in the trace, and changes the signs in the
density matrix where they differ. The trajectory then goes on the same way
too, until two states trade places within one step: the populations after such
a step depend on the signs.

The new model has its own work directory, here ``run_yucca-1``, and writes its
checkpoints there. A second restart reads ``run_yucca-1/checkpoint.yml``.


Managing yucca output files
---------------------------
The output of yucca goes to the work directory of the model. That of making the
model is ``yucca.reference``. Each later calculation writes to ``yucca.current``,
which is renamed when it is done. The ``keep_output`` parameter controls how
many of these files are kept, as it does for ``TMModel``:

* ``keep_output=0`` (default) — rename ``yucca.current`` to ``yucca.last``
  after each step. Only the most recent output is preserved.
* ``keep_output=-1`` — keep all outputs. Each step produces a numbered file
  (``yucca.1``, ``yucca.2``, ...), and one more when it computes another force
  after a hop.
* ``keep_output=N`` (positive integer) — keep the last *N* outputs. Older
  numbered files are deleted automatically.

The trace also records how yucca computed each step. In the YAML log this is
the ``record`` of the ``electronics``: the starting orbitals that converged
and their iterations, the squared overlap of each state with the state that it
continues from the step before, and yucca's warnings.


Advice
------

*  A step starts from orbitals extrapolated from the last few steps. If it does
   not converge, yucca tries again from the orbitals of the last step, and then
   from scratch. When all of that fails, the run stops with a
   ``mudslide.exceptions.ConvergenceError`` that names the output file.

*  TDA and TDDFT describe crossings between excited states, but not those with
   the ground state. Use ``forced_hop_threshold`` to end up on the ground state
   when the gap closes, as in the example.
