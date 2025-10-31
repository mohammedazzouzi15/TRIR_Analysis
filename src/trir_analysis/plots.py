import numpy as np
import matplotlib.pyplot as plt
import os

# Set global font sizes for all plots
plt.rcParams.update({
    'font.size': 14,           # Default text size
    'axes.labelsize': 16,      # Axis labels
    'axes.titlesize': 18,      # Subplot titles
    'xtick.labelsize': 14,     # X-axis tick labels
    'ytick.labelsize': 14,     # Y-axis tick labels
    'legend.fontsize': 12,     # Legend text
    'figure.titlesize': 20     # Figure title
})


def plot_kinetic_comparison(
    time_delays,
    experimental_traces,
    fitted_traces,
    wavelength_labels,
    model_params=None,
    model=None,
    save_path=None,
    csv_exporter=None,
):
    """
    Plot comparison between experimental and fitted kinetic traces with state contributions.

    Parameters:
    -----------
    time_delays : array
        Time delays in ps
    experimental_traces : array
        Experimental kinetic traces [n_times x n_wavelengths]
    fitted_traces : array
        Fitted kinetic traces [n_times x n_wavelengths]
    wavelength_labels : array
        Labels for each wavelength
    model_params : dict, optional
        Fitted model parameters
    model : ThreeStateKineticModel, optional
        The fitted kinetic model to extract state populations and amplitudes
    save_path : str, optional
        Path to save the figure
    """
    n_traces = experimental_traces.shape[1]

    # Determine figure name for CSV files
    figure_name = "kinetic_model_comparison"
    if save_path:
        figure_name = os.path.splitext(os.path.basename(save_path))[0]

    # Create subplots
    fig, axes = plt.subplots(2, int(np.ceil(n_traces / 2)), figsize=(15, 10))
    if n_traces == 1:
        axes = [axes]
    elif n_traces <= 2:
        axes = axes.flatten()
    else:
        axes = axes.flatten()

    colors = plt.cm.Set1(np.linspace(0, 1, n_traces))
    wavelengths_array = np.arange(1200, 1700, 1)  # cm-1 for IR spectra)

    # Extract state populations and amplitudes if model is provided
    state_contributions = None
    if (
        model is not None
        and hasattr(model, "fitted_populations")
        and hasattr(model, "fitted_params")
    ):
        gs_IR, ex_IR, p_IR = (
            np.zeros(len(wavelengths_array)),
            np.zeros(len(wavelengths_array)),
            np.zeros(len(wavelengths_array)),
        )
        sigma = 5  # Standard deviation for Gaussian smoothing

        if model.fitted_populations is not None and model.fitted_params is not None:
            populations = model.fitted_populations  # [n_times x 3] for [GS, EX, P]
            amplitudes = model.fitted_params["amplitudes"]  # [n_wavelengths x 3]

            # Calculate individual state contributions for each wavelength
            state_contributions = []
            for i in range(n_traces):
                # Get amplitudes for this wavelength
                amp_gs, amp_ex, amp_p = amplitudes[i]
                gs_IR = gs_IR + amp_gs * np.exp(
                    -0.5 * ((wavelengths_array - model.wavelengths[i]) / sigma) ** 2
                )
                ex_IR = ex_IR + amp_ex * np.exp(
                    -0.5 * ((wavelengths_array - model.wavelengths[i]) / sigma) ** 2
                )
                p_IR = p_IR + amp_p * np.exp(
                    -0.5 * ((wavelengths_array - model.wavelengths[i]) / sigma) ** 2
                )

                # Calculate contributions: population * amplitude
                contrib_gs = populations[:, 0] * amp_gs
                contrib_ex = populations[:, 1] * amp_ex
                contrib_p = populations[:, 2] * amp_p

                state_contributions.append([contrib_gs, contrib_ex, contrib_p])

    for i in range(n_traces):
        ax = axes[i] if i < len(axes) else axes[-1]

        # Prepare data dictionary for CSV export
        panel_title = f"{wavelength_labels[i]}_cm_inv"
        csv_data = {
            "Time_Delay_ps": time_delays,
            "Experimental_DeltaOD": experimental_traces[:, i],
            "Fitted_DeltaOD": fitted_traces[:, i],
        }

        # Plot experimental data
        ax.plot(
            time_delays,
            experimental_traces[:, i],
            "o",
            color=colors[i],
            label="Experimental",
            markersize=4,
            alpha=0.7,
        )

        # Plot fitted data
        ax.plot(
            time_delays,
            fitted_traces[:, i],
            "-",
            color=colors[i],
            label="3-State Model",
            linewidth=2,
        )

        # Plot state contributions if available
        if state_contributions is not None:
            contrib_gs, contrib_ex, contrib_p = state_contributions[i]

            # Add state contributions to CSV data
            csv_data["GS_contribution"] = contrib_gs
            csv_data["EX_contribution"] = contrib_ex
            csv_data["P_contribution"] = contrib_p

            # Plot individual state contributions with thinner lines and transparency
            ax.plot(
                time_delays,
                contrib_gs,
                "--",
                color="blue",
                label="GS contribution",
                linewidth=1.5,
                alpha=0.7,
            )
            ax.plot(
                time_delays,
                contrib_ex,
                "--",
                color="red",
                label="EX contribution",
                linewidth=1.5,
                alpha=0.7,
            )
            ax.plot(
                time_delays,
                contrib_p,
                "--",
                color="green",
                label="P contribution",
                linewidth=1.5,
                alpha=0.7,
            )

        # Calculate R-squared
        ss_res = np.sum((experimental_traces[:, i] - fitted_traces[:, i]) ** 2)
        ss_tot = np.sum(
            (experimental_traces[:, i] - np.mean(experimental_traces[:, i])) ** 2
        )
        r_squared = 1 - (ss_res / ss_tot) if ss_tot > 0 else 0

        # Add R-squared to CSV data
        csv_data["R_squared"] = [r_squared] * len(
            time_delays
        )  # Repeat value for all time points

        # Save CSV data for this panel
        if csv_exporter:
            csv_exporter.save_panel_data(csv_data, figure_name, panel_title)

        ax.set_xlabel("Time Delay (ps)")
        ax.set_ylabel("ΔOD")
        ax.set_title(f"{wavelength_labels[i]} cm⁻¹ (R² = {r_squared:.3f})")

        # Adjust legend positioning based on whether state contributions are shown
        if state_contributions is not None:
            ax.legend(
                loc="best", fontsize=12, ncol=2
            )  # 2 columns for more lines
        else:
            ax.legend()

        ax.grid(True, alpha=0.3)
        ax.set_xscale("symlog")
        ax.axhline(y=0, color="black", linestyle="--", alpha=0.5)

    # Hide unused subplots
    # for i in range(n_traces, len(axes)):
    # axes[i].set_visible(False)

    # Add model parameters as text
    if model_params is not None and model_params["success"]:
        fig.text(
            0.02,
            0.02,
            f", k₋₁={model_params['k_1']:.4f}, "
            f"k₂={model_params['k2']:.4f}, k₃={model_params['k3']:.4f}\n"
            f" τ₋₁={1 / model_params['k_1']:.1f}, "
            f"τ₂={1 / model_params['k2']:.1f}, τ₃={1 / model_params['k3']:.1f}",
            fontsize=14,
            bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.8),
        )

    plt.tight_layout()
    plt.subplots_adjust(bottom=0.15)

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
        print(f"Kinetic comparison saved to: {save_path}")
