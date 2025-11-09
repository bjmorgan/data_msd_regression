import numpy as np
import pandas as pd
import msd_analysis as msd

n_steps_values = np.logspace(6, 8, 3, base=2, dtype=int)  
max_lag_values = np.logspace(6, 8, 3, base=2, dtype=int)
lattice_size = (5, 5, 5)  
n_atoms = np.prod(lattice_size) - 1 # 124 atoms
vacancy_generator = lambda n: msd.vacancy.generate_vacancy_diffusion_ensemble(n, lattice_size)
n_simulations = 8192

print("Running vacancy diffusion analysis with time averaging...")
results_with = msd.run_analysis(
    n_steps_values, max_lag_values,
    n_simulations=n_simulations,
    n_particles=n_atoms,
    random_seed=42,
    time_average=True,
    trajectory_generator=vacancy_generator, 
    lattice_size=lattice_size
)

print("\nRunning vacancy diffusion analysis without time averaging...")
results_without = msd.run_analysis(
    n_steps_values, max_lag_values,
    n_simulations=n_simulations,
    n_particles=n_atoms,
    random_seed=42,
    time_average=False,
    trajectory_generator=vacancy_generator,
    lattice_size=lattice_size
)

df_with = msd.results_to_dataframe(results_with)
df_without = msd.results_to_dataframe(results_without)
df_all = pd.concat([df_with, df_without], ignore_index=True)

filename = f'../data/vacancy_results_nsim{n_simulations}_lattice5x5x5.csv'
df_all.to_csv(filename, index=False)
print(f"Results saved to {filename}")
