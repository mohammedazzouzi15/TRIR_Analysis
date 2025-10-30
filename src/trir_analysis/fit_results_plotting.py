import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd

# Import logging utilities
try:
    from .simple_logging import log_statistics, setup_script_logging
except ImportError:
    import sys
    import os
    sys.path.append(os.path.dirname(__file__))
    from simple_logging import log_statistics, setup_script_logging

# Set up logging for this module
logger = setup_script_logging("fit_results_plotting")


def read_fit_results(file_path):
    """
    Reads the fit_results.txt file using pandas and returns the data as a DataFrame.

    Parameters:
    -----------
    file_path : str
        Path to the fit_results.txt file.

    Returns:
    --------
    data : pd.DataFrame
        DataFrame containing the data from the file. Columns: [k1, k2, k3, k_2, chi_squared].
    """
    df = pd.read_csv(file_path)  # Read with header
    return df


def plot_fit_results(data, y, xscales, xlabel, chi_thresholds=None):
    """
    Plots the fit results with log-scaled histograms.
    Plot all the columns against y in separate panels with different chi-squared thresholds.
    """
    if chi_thresholds is None:
        chi_thresholds = [0.06, 20]
    
    # Get columns to plot (exclude the y column)
    plot_columns = [col for col in data.columns if col != y]  # and col != " k2"]
    num_columns = len(plot_columns)

    fig, axes = plt.subplots(nrows=num_columns, ncols=1, figsize=(10, 3 * num_columns))

    # Ensure axes is always a list for consistency
    if num_columns == 1:
        axes = [axes]

    # Define chi-squared thresholds and colors
    colors = ["red", "orange", "green", "blue"]

    for i, col in enumerate(plot_columns):
        ax = axes[i]

        for chi_threshold, color in zip(chi_thresholds, colors):
            # Filter data based on chi-squared threshold
            filtered_data = 1 / data[data[y] < chi_threshold][col].values
            log_statistics(
                logger,
                f"{xlabel[i]} with χ² < {chi_threshold}",
                filtered_data,
                chi_threshold
            )

            if len(filtered_data) > 0:
                # Convert to log10 scale
                if i == 0 and chi_threshold == 20:
                    sns.histplot(
                        filtered_data,
                        ax=ax,
                        kde=True,
                        stat="density",
                        alpha=0.6,
                        color=color,
                        label=f"χ² < {chi_threshold} (n={len(filtered_data)})",
                        bins=10,
                        log_scale=True,
                    )
                else:
                    # Create histogram with log scale
                    sns.histplot(
                        filtered_data,
                        ax=ax,
                        kde=True,
                        stat="density",
                        alpha=0.6,
                        color=color,
                        label=f"χ² < {chi_threshold} (n={len(filtered_data)})",
                        bins=20,
                        log_scale=True,
                    )
            ax.set_xlim(xscales[i])
        # Customize the subplot
        ax.set_xlabel(xlabel[i])
        ax.set_ylabel("Density")
        # ax.set_title(f'Distribution of {col} (log scale)')
        ax.legend()
        ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig("sampling_output/fit_results_exploration.png")
    # plt.show()
    return None


def plot_parameter_correlations(data, chi_threshold=5, xlabel=None):
    """
    Plot correlation matrix of parameters for fits with chi_squared < threshold.
    """
    # Filter data
    good_fits = data[data[" chi_squared"] < chi_threshold]

    # Select only parameter columns (exclude chi_squared)
    param_cols = [col for col in data.columns if "chi_squared" not in col]

    # Create log-transformed data for better visualization
    log_data = pd.DataFrame()
    for col in param_cols:
        log_data[f"log₁₀({col})"] = np.log10(good_fits[col])

    # Plot correlation heatmap
    plt.figure(figsize=(8, 6))
    correlation_matrix = log_data.corr()
    sns.heatmap(
        correlation_matrix,
        annot=True,
        cmap="coolwarm",
        center=0,
        square=True,
        fmt=".2f",
    )
    plt.title(f"Parameter Correlations (χ² < {chi_threshold}, n={len(good_fits)})")
    if xlabel is not None:
        plt.xticks(
            ticks=np.arange(len(xlabel)) + 0.5, labels=xlabel, rotation=45, ha="right"
        )
        plt.yticks(
            ticks=np.arange(len(xlabel)) + 0.5, labels=xlabel, rotation=45, ha="right"
        )
    plt.tight_layout()
    plt.savefig("sampling_output/parameter_correlations.png")

    return correlation_matrix



def plot_rate_distribution(data, chi_threshold, x_label=None):
    """Plot energy and yield distributions from fit results."""
    # Filter data
    good_fits = data[data[" chi_squared"] < chi_threshold]

    logger.info("Filtering data with χ² < %s", chi_threshold)
    logger.info("Available columns: %s", good_fits.columns.tolist())
    energy_distribution = 26 * np.log(good_fits[" k2"] / good_fits[" k3"])
    yield_distribution = (1 - 1/ (1 + (good_fits[" k2"] ) / good_fits[" k3"])) * 100
    fig, ax = plt.subplots(1, 2, figsize=(12, 5))

    sns.histplot(
        energy_distribution,
        ax=ax[0],
        kde=True,
        stat="density",
        alpha=0.6,
        label=f"χ² < {chi_threshold} (n={len(energy_distribution)})",
        bins=10,
        log_scale=False,
    )
    ax[0].set_xlabel("Difference in Energy between S1 and P (meV)", fontsize=16)
    ax[0].set_ylabel("Density", fontsize=16)

    sns.histplot(
        yield_distribution,
        ax=ax[1],
        kde=True,
        stat="density",
        alpha=0.6,
        label=f"χ² < {chi_threshold} (n={len(yield_distribution)})",
        bins=10,
        log_scale=False,
    )
    ax[1].set_xlabel("Polaron Yield (%)", fontsize=16)
    ax[1].set_ylabel("Density", fontsize=16)

    plt.tight_layout()
    plt.savefig("sampling_output/energy_distribution.png")
    
    # Log energy distribution statistics
    log_statistics(
        logger,
        f"Difference in Energy between S1 and P (meV) with χ² < {chi_threshold}",
        energy_distribution,
        chi_threshold
    )
