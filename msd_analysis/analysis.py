"""Analysis workflow functions for running MSD regression comparisons."""

import numpy as np
import pandas as pd
import scipp as sc
from joblib import Parallel, delayed
from tqdm.notebook import tqdm
from kinisi.analyze import DiffusionAnalyzer
import MDAnalysis as mda
from MDAnalysis.coordinates.memory import MemoryReader
from typing import Tuple

from .core import (
    generate_3d_random_walk_ensemble,
    calculate_msd_with_time_avg,
    calculate_msd_no_time_avg,
    fit_generalized_vectorized
)
from .utils import RegressionResult


def analyze_condition(n_steps: int, max_lag: int, n_simulations: int, 
                      n_particles: int, base_seed: int, 
                      time_average: bool = True, 
                      trajectory_generator: callable = None, 
                      lattice_size: Tuple[float] = (5., 5., 5.)) -> dict:
    """
    Analyze diffusion coefficient estimation for a single (n_steps, max_lag) condition.
    
    Generates multiple trajectory realizations, calculates MSDs, and estimates
    diffusion coefficients using OLS, WLS, and GLS regression methods.
    
    Args:
        n_steps: Number of simulation timesteps for trajectory generation.
        max_lag: Maximum lag time for MSD calculation and fitting.
        n_simulations: Number of independent trajectory realizations to generate.
        n_particles: Number of particles/atoms in the system. Used for ensemble 
            averaging and passed to trajectory generator if applicable.
        base_seed: Base random seed for reproducibility. Each simulation gets 
            base_seed + i.
        time_average: If True, use time-origin averaging in MSD calculation.
            If False, use only t=0 as the origin.
        trajectory_generator: Function that takes n_steps and returns positions 
            array with shape (n_particles, n_steps + 1, 3). If None, defaults 
            to random walk ensemble.
        
    Returns:
        Dictionary with keys 'ols', 'wls', 'wls_sqrtlag', 'gls', each containing
        a RegressionResult object with fitted diffusion coefficients and statistics.
        
    Note:
        The trajectory generator should return cumulative displacements from origin
        (not absolute positions) to ensure correct MSD calculation with PBC.
    """
    if trajectory_generator is None:
        trajectory_generator = lambda n: generate_3d_random_walk_ensemble(n, n_particles)
    
    msd_func = calculate_msd_with_time_avg if time_average else calculate_msd_no_time_avg
    
    def generate_single_msd(seed):
        np.random.seed(seed)
        positions = trajectory_generator(n_steps)
        lags, msd_vals = msd_func(positions, max_lag)
        return lags, msd_vals
    
    seeds = [base_seed + i for i in range(n_simulations)]
    msd_results = Parallel(n_jobs=-1, batch_size='auto')(
        delayed(generate_single_msd)(seed) for seed in seeds
    )

    lags = msd_results[0][0]
    msd_matrix = np.array([msd for _, msd in msd_results]).T
    msd_at_max_lag = np.mean(msd_matrix[-1, :]) 
    
    # Calculate weight matrices for each regression method
    cov_matrix = np.cov(msd_matrix, ddof=1)
    W_ols = np.eye(len(lags))
    W_wls = np.linalg.pinv(np.diag(np.diag(cov_matrix)))
    W_wls_sqrt = np.diag(1.0 / np.sqrt(lags))
    W_gls = np.linalg.pinv(cov_matrix)
    
    d_ols = fit_generalized_vectorized(lags, msd_matrix, W_ols)
    d_wls = fit_generalized_vectorized(lags, msd_matrix, W_wls)
    d_wls_sqrtlag = fit_generalized_vectorized(lags, msd_matrix, W_wls_sqrt)
    d_gls = fit_generalized_vectorized(lags, msd_matrix, W_gls)

    dims = np.tile([*lattice_size, 90.0, 90.0, 90.0], (n_steps+1, 1))

    d_kinisi = np.zeros_like(d_gls)
    seeds_kinisi = seeds + [2 * base_seed + i for i in range(n_simulations)]
    i=0
    j=0
    while i < n_simulations:
        np.random.seed(seeds_kinisi[j])
        j += 1
        positions = np.transpose(trajectory_generator(n_steps), (1, 0, 2))
        u = mda.Universe.empty(positions.shape[1], trajectory=True)
        u.add_TopologyAttr('name', [f'Atom{i}' for i in range(positions.shape[1])])
        u.add_TopologyAttr('type', ['A'] * positions.shape[1])
        u.trajectory = MemoryReader(positions, dimensions=dims, delta=1.0)

        time_step = 1 * sc.Unit('fs')
        step_skip = 1
        dt = sc.arange(dim='time interval', start=time_step, stop=time_step * max_lag, step=time_step)
        d = DiffusionAnalyzer.from_universe(u, time_step=time_step, step_skip=step_skip, specie='A', dt=dt, progress=False)
        d.diffusion(d.dt.min(), progress=False)
        if d.D.values.mean() * 10 > d_gls.mean() * 10:
            print('Unphysical', d.D.values.mean() * 10)
            continue
        if d.D.values.mean() * 10 < d_gls.mean() / 10:
            print("Unphysical", d.D.values.mean() * 10)
            continue
        d_kinisi[i] = d.D.values.mean() * 10
        # print(d.D.values.mean(), i, j)
        i+=1
    
    return {
        'ols': RegressionResult('OLS', d_ols, n_steps, max_lag, 
                               time_average, n_particles, n_simulations, msd_at_max_lag),
        'wls': RegressionResult('WLS', d_wls, n_steps, max_lag, 
                               time_average, n_particles, n_simulations, msd_at_max_lag),
        'wls_sqrtlag': RegressionResult('WLS-SqrtLag', d_wls_sqrtlag, n_steps, max_lag, 
                                        time_average, n_particles, n_simulations, msd_at_max_lag),
        'gls': RegressionResult('GLS', d_gls, n_steps, max_lag, 
                               time_average, n_particles, n_simulations, msd_at_max_lag),
        'kinisi': RegressionResult('kinisi', d_kinisi, n_steps, max_lag, time_average, n_particles, n_simulations, msd_at_max_lag)
    }

def run_analysis(n_steps_values, max_lag_values, n_simulations, n_particles,
                 random_seed, time_average=True, trajectory_generator=None, 
                 lattice_size=(5., 5., 5.)):
    """
    Run complete analysis for all conditions.
    
    Args:
        trajectory_generator: Function that takes n_steps and returns positions array.
                            If None, uses random walk.
    """
    if time_average:
        print(n_steps_values)
        conditions = [(i, j, n, m) for i, n in enumerate(n_steps_values[::-1]) 
                     for j, m in enumerate(max_lag_values) if m <= n]
        conditions = [(i, i, n, n) for i, n in enumerate(n_steps_values)]
    else:
        conditions = [(i, i, n, n) for i, n in enumerate(n_steps_values)]

    print(conditions)
    
    print(f"Analyzing {len(conditions)} conditions {'with' if time_average else 'without'} time averaging")
    
    results = {}
    for i, j, n_steps, max_lag in tqdm(conditions, desc="Conditions"):
        print(n_steps, max_lag)
        base_seed = random_seed + i * 1000 + j * 10000
        results[(n_steps, max_lag)] = analyze_condition(
            n_steps, max_lag, n_simulations, n_particles, base_seed, 
            time_average, trajectory_generator, lattice_size
        )
    
    return results


def results_to_dataframe(results: dict) -> pd.DataFrame:
    """Convert results to DataFrame for analysis."""
    records = []
    for (n_steps, max_lag), method_results in results.items():
        for method_name, result in method_results.items():
            records.append({
                'n_steps': n_steps,
                'max_lag': max_lag,
                'method': method_name.upper(),
                'mean': result.mean,
                'std': result.std,
                'var': result.var,
                'n_valid': result.n_valid,
                'time_averaged': result.time_averaged,
                'n_particles': result.n_particles,
                'n_simulations': result.n_simulations,
                'fitting_fraction': max_lag / n_steps,
                'is_diagonal': n_steps == max_lag,
                'msd_at_max_lag': result.msd_at_max_lag,
            })
    
    return pd.DataFrame(records)
