import mudslide
from mudslide.units import *

if __name__ == "__main__":
    mudslide.print_header()

    model = mudslide.models.YuccaModel("water.yml")

    X = model._position
    velocities = mudslide.math.boltzmann_velocities(model.mass,
                                                    temperature=300.0,
                                                    coords=X,
                                                    seed=1234)

    traj = mudslide.SurfaceHoppingMD(model,
                                     X,
                                     velocities,
                                     2,
                                     tracer="yaml",
                                     dt=0.25 * fs,
                                     seed_sequence=1234,
                                     forced_hop_threshold=0.2 * eV,
                                     max_steps=40)

    results = traj.simulate()

    with open('water_egylog.txt', 'w') as f:
        results.print_egylog(file=f)

    mudslide.io.write_trajectory_xyz(model, results, 'water_trajectory.xyz')
