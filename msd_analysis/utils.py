"""Data structures and utility functions."""

from dataclasses import dataclass
import numpy as np

@dataclass
class RegressionResult:
    """Results from regression analysis."""
    method: str
    values: np.ndarray
    n_steps: int
    max_lag: int
    time_averaged: bool
    n_particles: int
    n_simulations: int
    msd_at_max_lag: float
    
    @property
    def mean(self) -> float:
        return np.nanmean(self.values)
    
    @property
    def std(self) -> float:
        return np.nanstd(self.values, ddof=1)
    
    @property
    def var(self) -> float:
        return np.nanvar(self.values, ddof=1)
    
    @property
    def n_valid(self) -> int:
        return np.sum(~np.isnan(self.values))


def calculate_usler_variance(n_particles: int, 
                             msd_at_max_lag: float,
                             n_dim: int = 3,
                             D_true: float = 1.0,
                             jump_distance_squared: float = 6.0) -> float:
    """
    Calculate the Usler estimate for variance using empirical formula.
    
    Args:
        n_particles: Number of particles
        msd_at_max_lag: MSD at maximum lag time
        n_dim: Dimensionality (3 for 3D)
        D_true: True diffusion coefficient  
        jump_distance_squared: Jump distance squared (6 for cubic lattice)
    """
    # Fraction of particles that have jumped
    f_jumped = 1 - np.exp(-msd_at_max_lag / jump_distance_squared)
    n_effective = n_particles * f_jumped
    
    if n_effective < 1:
        return np.inf
        
    u_rel = np.sqrt(2 / (n_dim * n_effective))
    return (u_rel * D_true)**2