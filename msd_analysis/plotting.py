"""Plotting functions for MSD regression analysis."""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.figure
import pandas as pd
from dataclasses import dataclass


# Apply figure formatting (required dependency)
from figure_formatting import figure_formatting as ff
ff.set_formatting()

from .utils import calculate_usler_variance

@dataclass
class ScalingGuide:
    """Scaling guide line with optional text label positioned relative to line."""
    x_range: list[float]
    y_scale: float
    exponent: float
    label: str = None
    label_x_shift: float = 0.0  # Log space shift from center
    label_y_shift: float = -0.05  # Log space shift from line
    color: str = 'k'
    alpha: float = 0.5
    reference_x: float = 256  # Reference point for scaling
    
    def plot(self, ax: plt.Axes) -> None:
        """Plot this scaling guide on the given axis."""
        x_theory = np.array(self.x_range)
        y_theory = self.y_scale * (self.reference_x / x_theory**(-self.exponent))
        ax.loglog(x_theory, y_theory, '-', color=self.color, alpha=self.alpha)
        
        if self.label:
            # Position label relative to line (in log space)
            x_center = np.sqrt(self.x_range[0] * self.x_range[1])
            x_label = x_center * (10 ** self.label_x_shift)
            y_on_line = self.y_scale * (self.reference_x / x_label**(-self.exponent))
            y_label = y_on_line * (10 ** self.label_y_shift)
            ax.text(x_label, y_label, self.label, fontsize=8, ha='center')

def get_method_colors(n_colors: int, color_range: tuple[float, float] = (0.2, 0.8)) -> np.ndarray:
    """Get consistent colors from viridis colormap.
    
    Args:
        n_colors: Number of colors needed.
        color_range: Range within colormap to use (0-1).
    
    Returns:
        Array of RGBA color values.
    """
    return plt.cm.viridis(np.linspace(color_range[0], color_range[1], n_colors))


def format_log_axis(
    ax: plt.Axes, 
    df: pd.DataFrame | None = None,
    n_steps_values: np.ndarray | None = None,
    xlabel: str = '$t_\\mathrm{sim}$',
    ylabel: str = '$\\sigma^2[\\widehat{D}^*]$',
    show_ylabel: bool = True
) -> None:
    """Apply common formatting for log-log plot axes.
    
    Args:
        ax: Matplotlib axis to format.
        df: DataFrame to extract n_steps values from (if n_steps_values not provided).
        n_steps_values: Values for x-axis ticks (extracted from df if not provided).
        xlabel: X-axis label.
        ylabel: Y-axis label.
        show_ylabel: Whether to show y-axis label.
    """
    ax.set_box_aspect(1)
    
    # Auto-extract n_steps if needed
    if n_steps_values is None and df is not None:
        if 'is_diagonal' in df.columns:
            n_steps_values = sorted(df[df['is_diagonal']]['n_steps'].unique())
        else:
            n_steps_values = sorted(df['n_steps'].unique())
    
    if n_steps_values is not None:
        ax.xaxis.set_minor_locator(plt.NullLocator())
        ax.set_xticks(n_steps_values[::2])
        ax.set_xticklabels(n_steps_values[::2])
    
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel if show_ylabel else '')

def add_legend(
    ax: plt.Axes,
    reverse_order: bool = False,
    outside: bool = False,
    fontsize: int = 8,
    **kwargs
) -> None:
    """Add legend with common configurations.
    
    Args:
        ax: Axis to add legend to.
        reverse_order: Whether to reverse the order of legend entries.
        outside: If True, place legend outside plot area (right side).
        fontsize: Font size for legend text.
        **kwargs: Additional arguments passed to ax.legend().
    """
    handles, labels = ax.get_legend_handles_labels()
    
    if reverse_order:
        handles = handles[::-1]
        labels = labels[::-1]
    
    # Set defaults based on position
    if outside:
        kwargs.setdefault('bbox_to_anchor', (1.1, 1.05))
    else:
        kwargs.setdefault('loc', 'best')
    
    ax.legend(handles, labels, fontsize=fontsize, **kwargs)


def add_usler_line(
    ax: plt.Axes,
    df_diagonal: pd.DataFrame,
    plateau: bool = True,
    **kwargs) -> None:
    """
    Adds the estimated variance in D* from Usler et al.
    J. Comp. Chem. (2022) doi:10.1002/jcc.27090
    
    sigma^2_rel = 2 / (d * N_atoms * (1 - exp(-max_msd / jump_distance^2)))
    
    Args:
        ax: Axis to plot on
        df_diagonal: DataFrame with diagonal cases
        plateau: If True, plot constant plateau value. If False, calculate empirical values.
        **kwargs: Override or add to default plot parameters
    """
    if df_diagonal.empty:
        return
    
    df_ols = df_diagonal[df_diagonal['method'] == 'OLS']
    if df_ols.empty:
        return
    
    # Default plot parameters
    plot_params = {
        'color': '#D55E00',
        'linestyle': '-',
        'linewidth': 1.5 if plateau else 1.0,
        'alpha': 0.8,
        'marker': None if plateau else 'o',
        'markersize': 2,
        'label': 'Usler plateau' if plateau else 'Usler empirical'
    }
    
    # Update with any provided kwargs
    plot_params.update(kwargs)
    
    # Get n_particles (should be same for all)
    n_particles = df_ols['n_particles'].iloc[0]
    
    if plateau:
        # Direct calculation for long-time limit: var = 2/(d*N) for D=1
        usler_var = 2.0 / (3 * n_particles)  # d=3 for 3D
        ax.axhline(usler_var, **plot_params)
    else:
        # Empirical calculation at each time point
        df_ols = df_ols.sort_values('n_steps')
        
        usler_vars = []
        for _, row in df_ols.iterrows():
            usler_var = calculate_usler_variance(
                n_particles=row['n_particles'],
                msd_at_max_lag=row['msd_at_max_lag'],
                D_true=row['mean']
            )
            usler_vars.append(usler_var)
        
        ax.loglog(df_ols['n_steps'].values, usler_vars, **plot_params)


def get_diagonal_data(df: pd.DataFrame) -> pd.DataFrame:
    """Extract diagonal cases from DataFrame.
    
    Args:
        df: Full results DataFrame.
        
    Returns:
        Filtered DataFrame with only diagonal cases.
    """
    return df.query('is_diagonal').copy()


def filter_method_data(
    df: pd.DataFrame,
    method: str,
    time_averaged: bool | None = None
) -> pd.DataFrame:
    """Filter DataFrame for specific method and optionally time averaging.
    
    Args:
        df: Results DataFrame.
        method: Method name (e.g., 'OLS', 'WLS', 'GLS').
        time_averaged: If specified, filter by time averaging status.
        
    Returns:
        Filtered and sorted DataFrame.
    """
    # Ensure method name is uppercase
    method = method.upper()
    
    # Build query string
    query_parts = [f'method == "{method}"']
    if time_averaged is not None:
        query_parts.append(f'time_averaged == {time_averaged}')
    
    query_str = ' and '.join(query_parts)
    return df.query(query_str).sort_values('n_steps')


def plot_data_if_exists(
    ax: plt.Axes,
    data: pd.DataFrame,
    x_col: str = 'n_steps',
    y_col: str = 'var',
    marker: str = 'o-',
    **kwargs
) -> None:
    """Plot data on log-log scale if DataFrame is not empty.
    
    Args:
        ax: Axis to plot on.
        data: DataFrame to plot (may be empty).
        x_col: Column name for x-axis.
        y_col: Column name for y-axis.
        marker: Marker style.
        **kwargs: Additional arguments for loglog.
    """
    if not data.empty:
        ax.loglog(data[x_col], data[y_col], marker, 
                 linewidth=kwargs.pop('linewidth', 1),
                 markersize=kwargs.pop('markersize', 2),
                 alpha=kwargs.pop('alpha', 0.8),
                 **kwargs)

def handle_usler(ax: plt.Axes, df: pd.DataFrame, usler: str = None) -> None:
     """
     Handle Usler line plotting with validation.
     
     Args:
         ax: Axis to plot on.
         df: DataFrame (should already be filtered for diagonal cases if needed).
         usler: 'plateau', 'empirical', or None (skip).
         
     Raises:
         ValueError: If usler is not valid.
     """
     if usler is None:
         return
     
     valid_options = ['plateau', 'empirical']
     if usler not in valid_options:
         raise ValueError(f"usler must be one of {valid_options + [None]}, got '{usler}'")
     
     add_usler_line(ax, df, plateau=(usler == 'plateau'))
                 
# -----------------------------------------------------------------------------
# Main Plotting Functions
# -----------------------------------------------------------------------------

def plot_method_comparison(
    df: pd.DataFrame,
    plot_configs: list[tuple],
    title: str,
    figsize: tuple[float, float] = (4, 2),
    df_filter: str = 'is_diagonal and time_averaged',
    usler: str = 'plateau',
    scaling_guides: list[ScalingGuide] = None,
    **kwargs
) -> matplotlib.figure.Figure:
    """
    Generic function for method comparison plots.
    
    Args:
        df: Results DataFrame
        plot_configs: List of (method, time_avg, marker, color, label) tuples
        title: Plot title
        figsize: Figure size
        df_filter: Query string for filtering DataFrame
        usler: Usler line type
        scaling_guides: Optional scaling guides
        **kwargs: Additional arguments passed to plot_data_if_exists
    """
    fig, ax = plt.subplots(figsize=figsize)
    
    # Apply filtering
    df_filtered = df.query(df_filter) if df_filter else df
    
    # Plot each configuration
    for config in plot_configs:
        if len(config) == 5:  # (method, time_avg, marker, color, label)
            method, time_avg, marker, color, label = config
            data = filter_method_data(df_filtered, method, time_averaged=time_avg)
        else:  # (method, marker, color, label) - assumes df already filtered
            method, marker, color, label = config
            data = filter_method_data(df_filtered, method)
        
        plot_data_if_exists(ax, data, marker=marker, color=color, label=label, **kwargs)
    
    # Add scaling guides
    if scaling_guides:
        for guide in scaling_guides:
            guide.plot(ax)
    
    # Add Usler line
    handle_usler(ax, df_filtered, usler)
    
    # Format
    format_log_axis(ax, df_filtered)
    ax.set_title(title)
    add_legend(ax, outside=True)
    
    plt.tight_layout(pad=0.5)
    return fig
    
def plot_all_methods(
    df: pd.DataFrame,
    figsize: tuple[float, float] = (7, 2),
    scaling_guides: dict[str, list[ScalingGuide]] = None
) -> matplotlib.figure.Figure:
    """Create 3-panel plot comparing OLS, WLS, and GLS methods."""
    fig, axes = plt.subplots(1, 4, figsize=figsize)
    fig.subplots_adjust(wspace=0.15)
    
    # Get unique values for setup
    max_lag_values = sorted(df['max_lag'].unique())
    colors = get_method_colors(len(max_lag_values), color_range=(0, 1))
    
    methods = [
        ('OLS', '(a) OLS'),
        ('WLS', '(b) WLS'),
        ('GLS', '(c) GLS'),
        ('KINISI', '(d) kinisi')
    ]
    
    for idx, ((method, title), ax) in enumerate(zip(methods, axes)):
        # Plot data for each max_lag value
        df_method = filter_method_data(df, method)
        for j, max_lag in enumerate(max_lag_values):
            data = df_method.query(f'max_lag == {max_lag}')
            plot_data_if_exists(ax, data, color=colors[j], 
                              label=f'$\\Delta t_{{\\max}}$ = {max_lag}')
        
        # Add scaling guides
        if scaling_guides and method in scaling_guides:
            for s in scaling_guides[method]:
                s.plot(ax)
        
        format_log_axis(ax, df, show_ylabel=(idx == 0))
        ax.set_title(title)
    
    # Add legend to last subplot
    add_legend(axes[-1], reverse_order=True, outside=True)
    
    plt.tight_layout(rect=[0, 0, 1, 1], w_pad=2.0)
    return fig


def plot_comparison_time_averaging(
    df: pd.DataFrame,
    figsize: tuple[float, float] = (7, 2),
    usler: str = 'plateau'
) -> matplotlib.figure.Figure:
    """Create comparison plot for time averaging effect.
    
    Args:
        df: Results DataFrame.
        figsize: Figure size as (width, height).
        usler: 'plateau', 'empirical', or None for Usler line type.
    """
    fig, axes = plt.subplots(1, 4, figsize=figsize)
    fig.subplots_adjust(wspace=0.15)
  
    # Get diagonal cases
    df_diagonal = get_diagonal_data(df)
    
    # Colors for with/without time averaging
    colors = get_method_colors(2)
    
    # Method configurations: (method, title, show_usler)
    methods = [
        ('OLS', '(a) OLS', True),
        ('WLS', '(b) WLS', False),
        ('GLS', '(c) GLS', False),
        ('KINISI', '(d) kinisi', False)
    ]
    
    for idx, ((method, title, show_usler), ax) in enumerate(zip(methods, axes)):
        # Get data for this method
        df_method = df_diagonal.query(f'method == "{method}"')
        
        # Plot configurations with colors: (time_avg, marker, color, label)
        plot_configs = [
            (False, 's-', colors[1], 'No time avg'),
            (True, 'o-', colors[0], 'With time avg')
        ]
        
        for time_avg, marker, color, label in plot_configs:
            data = df_method[df_method['time_averaged'] == time_avg].sort_values('n_steps')
            print(method)
            print(data)
            plot_data_if_exists(ax, data, marker=marker, color=color, label=label)
        
        # Add Usler line only to OLS subplot
        if show_usler:
            handle_usler(ax, df_diagonal, usler)
        
        format_log_axis(ax, df_diagonal, show_ylabel=(idx == 0))
        ax.set_title(title)
    
    # Add legend to last subplot
    add_legend(axes[-1], outside=True)
    
    plt.tight_layout(rect=[0, 0, 1, 1], w_pad=2.0)
    return fig

def plot_wls_comparison(df: pd.DataFrame, figsize=(4, 2), usler='plateau'):
    """Plot comparing WLS with different weight schemes."""
    colors = get_method_colors(2)
    plot_configs = [
        ('WLS_SQRTLAG', 'v-', colors[0], 'WLS-SqrtLag ($w \\propto 1/\\sqrt{\\Delta t}$)'),
        ('WLS', 'o-', colors[1], 'WLS-proper ($w \\propto 1/\\sigma^2$)')
    ]
    
    return plot_method_comparison(
        df, plot_configs,
        title='WLS: Effect of Weight Choice (with time averaging)',
        figsize=figsize,
        usler=usler
    )

def plot_comprehensive_wls_comparison(df: pd.DataFrame, figsize=(4, 2), usler='plateau'):
    """Plot comprehensive comparison of OLS, WLS variants."""
    colors = get_method_colors(4, color_range=(0.1, 0.9))
    plot_configs = [
        ('OLS', False, 's-', colors[0], 'OLS (no time avg)'),
        ('WLS_SQRTLAG', True, 'v-', colors[1], 'WLS-1/√Δt (with time avg)'),
        ('WLS', False, '^-', colors[2], 'WLS-proper (no time avg)'),
        ('WLS', True, 'o-', colors[3], 'WLS-proper (with time avg)')
    ]
    
    return plot_method_comparison(
        df, plot_configs,
        title='WLS Comparison',
        df_filter='is_diagonal',
        figsize=figsize,
        usler=usler
    )
    
def plot_methods_single_panel(df: pd.DataFrame, figsize=(4, 2), usler='empirical', 
                             scaling_guides: dict[str, ScalingGuide] = None):
    """Plot OLS, WLS, and GLS on single panel (time-averaged, diagonal only)."""
    colors = get_method_colors(4, color_range=(0.2, 0.8))
    plot_configs = [
        ('OLS', 'o-', colors[0], 'OLS'),
        ('WLS', 's-', colors[1], 'WLS'),
        ('GLS', '^-', colors[2], 'GLS'),
        ('KINISI', 'x-', colors[3], 'kinisi')
    ]
    
    # Convert dict of guides to list if provided
    guides_list = list(scaling_guides.values()) if scaling_guides else None
    
    return plot_method_comparison(
        df, plot_configs,
        title='Method Comparison (time-averaged, diagonal)',
        figsize=figsize,
        usler=usler,
        scaling_guides=guides_list
    )

def plot_ols_vs_wls_sqrtlag(df: pd.DataFrame, figsize=(4, 2), usler='plateau'):
    """Plot comparing OLS and WLS with sqrt(lag) weights."""
    colors = get_method_colors(4, color_range=(0.1, 0.9))
    plot_configs = [
        ('OLS', False, 's-', colors[0], 'OLS (no time avg)'),
        ('OLS', True, 'o-', colors[1], 'OLS (with time avg)'),
        ('WLS_SQRTLAG', False, '^-', colors[2], 'WLS-SqrtLag (no time avg)'),
        ('WLS_SQRTLAG', True, 'v-', colors[3], 'WLS-SqrtLag (with time avg)')
    ]
    
    return plot_method_comparison(
        df, plot_configs,
        title='OLS vs WLS-SqrtLag ($w \\propto 1/\\sqrt{\\Delta t}$)',
        df_filter='is_diagonal',  # Not filtering by time_averaged
        figsize=figsize,
        usler=usler
    )

def plot_ols_comparison(
        df: pd.DataFrame,
        figsize: tuple[float, float] = (4, 2),
        scaling_guide: ScalingGuide = None
    ) -> matplotlib.figure.Figure:
        """Plot OLS with time-averaging and without time-averaging comparison.
        
        Args:
            df: Results DataFrame.
            figsize: Figure size as (width, height).
            scaling_guide: Optional ScalingGuide object to add to plot.
        """
        fig, ax = plt.subplots(1, 1, figsize=figsize)
        
        # Get unique values for setup
        max_lag_values = sorted(df['max_lag'].unique())
        colors = get_method_colors(len(max_lag_values), color_range=(0, 1))
        
        # Plot time-averaged OLS data
        df_ols = filter_method_data(df, 'OLS')
        for j, max_lag in enumerate(max_lag_values):
            data = df_ols.query(f'max_lag == {max_lag} & time_averaged == True')
            plot_data_if_exists(ax, data, color=colors[j], 
                              label=f'$\\Delta t_{{\\max}}$ = {max_lag}')
        
        # Plot non-time-averaged OLS data as a single dataset in black
        df_ols_no_avg = filter_method_data(df, 'OLS', time_averaged=False)
        plot_data_if_exists(ax, df_ols_no_avg, color='black', alpha=0.7, label='No time avg.')
        
        # Add scaling guide if provided
        if scaling_guide:
            scaling_guide.plot(ax)
        
        format_log_axis(ax, df, show_ylabel=True)
        ax.set_title('OLS: Time-averaged vs. Single-origin')
        
        add_legend(ax, reverse_order=True, outside=True)
        
        plt.tight_layout()
        return fig