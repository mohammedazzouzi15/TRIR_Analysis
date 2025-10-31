"""Script to read and plot transient IR spectra data.

CUSTOMIZATION GUIDE:
===================
In the main() function, you can customize the following parameters:

1. time_range: Tuple (min_time, max_time) in ps to filter time delays
   - Example: (-100, 50) to analyze from -100 ps to 50 ps
   - Set to None to use all time points

2. wavelength_range: Tuple (min_wavelength, max_wavelength) in cm-1
   - Example: (1200, 1650) to focus on mid-IR region
   - Set to None to use full wavelength range

3. kinetic_peaks: List of wavelengths in cm-1 to show kinetic traces
   - Example: [1394, 1574, 1308, 1568] for specific IR peaks
   - These will be plotted as time-resolved traces

4. kinetic_ranges: List of ranges (+/-) around each kinetic peak in cm-1
   - Example: [5, 10, 3] for ranges of ±5, ±10, ±3 cm-1 around each peak
   - Single value applies to all peaks: 5 means ±5 cm-1 for all
   - Set to None or 0 to use single points instead of ranges

5. selected_times: List of time delays in ps for individual spectra
   - Example: [-100, -10, -1, 0, 1, 10, 50] for key time points
   - Set to None to auto-select representative times

The script will generate:
- Comprehensive overview plots (4-panel figure)
- Specific analysis plots (3-panel figure)
- Saved figure: "transient_ir_overview.png"
"""

import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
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


def save_panel_data_to_csv(data_dict, figure_name, panel_title, csv_folder="figure_data_csv"):
    """
    Save panel data to a CSV file.
    
    Parameters:
    -----------
    data_dict : dict
        Dictionary with column names as keys and data arrays as values
    figure_name : str
        Name of the figure (without extension)
    panel_title : str
        Title of the panel (will be cleaned for filename)
    csv_folder : str
        Folder name to store CSV files
    """
    # Create CSV folder if it doesn't exist
    if not os.path.exists(csv_folder):
        os.makedirs(csv_folder)
        print(f"Created folder: {csv_folder}")
    
    # Clean panel title for filename
    clean_panel_title = panel_title.replace(" ", "_").replace("(", "").replace(")", "").replace("=", "eq").replace("²", "2").replace("⁻¹", "inv").replace("cm", "cm").replace("°", "deg")
    
    # Create filename
    filename = f"{figure_name}_{clean_panel_title}.csv"
    filepath = os.path.join(csv_folder, filename)
    
    # Create DataFrame and save
    df = pd.DataFrame(data_dict)
    df.to_csv(filepath, index=False)
    print(f"Saved panel data: {filepath}")


def read_transient_ir_data(filepath):
    """
    Read transient IR spectra data from CSV file.

    Parameters:
    -----------
    filepath : str
        Path to the CSV file containing transient IR data

    Returns:
    --------
    time_delays : array
        Time delays in ps (first column)
    wavelengths : array
        Wavelengths in cm-1 (first row)
    data_matrix : array
        2D array of spectral data
    """
    # Read the CSV file
    df = pd.read_csv(filepath, index_col=0)

    # Extract wavelengths from column headers (convert to numeric)
    wavelengths = np.array([float(col) for col in df.columns])

    # Extract time delays from index (convert to numeric)
    time_delays = np.array([float(idx) for idx in df.index])

    # Extract the data matrix
    data_matrix = df.values

    return time_delays, wavelengths, data_matrix


def plot_transient_ir_spectra(
    time_delays,
    wavelengths,
    data_matrix,
    selected_times=None,
    wavelength_range=None,
    kinetic_peaks=None,
    kinetic_ranges=None,
    save_path=None,
):
    """
    Plot transient IR spectra.

    Parameters:
    -----------
    time_delays : array
        Time delays in ps
    wavelengths : array
        Wavelengths in cm-1
    data_matrix : array
        2D array of spectral data
    selected_times : list, optional
        List of specific time delays to plot
    wavelength_range : tuple, optional
        (min_wavelength, max_wavelength) to limit the x-axis
    kinetic_peaks : list, optional
        List of central wavelengths (cm-1) to show kinetic traces for
    kinetic_ranges : list, optional
        List of ranges (+/-) around each kinetic peak (cm-1).
        If None, uses single points. If single value, applies to all peaks.
        Example: [5, 10, 3] for ranges of ±5, ±10, ±3 cm-1 around each peak
    save_path : str, optional
        Path to save the figure
    """
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    
    # Create output folder for figures and CSV files
    output_folder = "transient_ir_figures"
    if not os.path.exists(output_folder):
        os.makedirs(output_folder)
        print(f"Created folder: {output_folder}")
    
    # Determine figure name for CSV files
    figure_name = "transient_ir_overview"
    if save_path:
        figure_name = os.path.splitext(os.path.basename(save_path))[0]

    # Define colors for different time delays
    colors = plt.cm.viridis(np.linspace(0, 1, len(time_delays)))

    # Plot 1: Individual spectra at selected times
    ax = axes[0, 0]
    if selected_times is None:
        # Select a few representative times
        indices = np.linspace(0, len(time_delays) - 1, 8, dtype=int)
        selected_times = time_delays[indices]
        selected_indices = indices
    else:
        selected_indices = [np.argmin(np.abs(time_delays - t)) for t in selected_times]
    
    # Prepare CSV data for spectra at selected times
    spectra_csv_data = {"Wavelength_cm_inv": wavelengths}
    
    for i, idx in enumerate(selected_indices):
        spectra_csv_data[f"Spectrum_at_{time_delays[idx]:.1f}_ps"] = data_matrix[idx, :]
        
        ax.plot(
            wavelengths,
            data_matrix[idx, :],
            label=f"{time_delays[idx]:.1f} ps",
            color=colors[idx],
            linewidth=1.5,
        )
    
    save_panel_data_to_csv(spectra_csv_data, figure_name, "Transient_IR_Spectra_at_Selected_Times", csv_folder=output_folder)

    # Add dots to show selected wavelengths for kinetic analysis
    colors_kinetic = plt.cm.Set1(np.linspace(0, 1, len(kinetic_peaks)))
    if kinetic_peaks is not None:
        for j, peak in enumerate(kinetic_peaks):
            # Determine the range for this peak
            if kinetic_ranges is not None:
                if isinstance(kinetic_ranges, (int, float)):
                    peak_range = kinetic_ranges
                elif len(kinetic_ranges) == 1:
                    peak_range = kinetic_ranges[0]
                elif j < len(kinetic_ranges):
                    peak_range = kinetic_ranges[j]
                else:
                    peak_range = kinetic_ranges[
                        -1
                    ]  # Use last range if not enough specified
            else:
                peak_range = 0  # Single point

            if peak_range > 0:
                # Show the range as a shaded region
                range_mask = (wavelengths >= peak - peak_range) & (
                    wavelengths <= peak + peak_range
                )
                range_wavelengths = wavelengths[range_mask]

                # Add shaded region on all spectra
                for i, idx in enumerate(selected_indices):
                    y_values = data_matrix[idx, range_mask]
                    if len(range_wavelengths) > 0:
                        ax.fill_between(
                            range_wavelengths,
                            y_values,
                            alpha=0.2,
                            color=colors_kinetic[j],
                        )

                # Add center point
                w_idx = np.argmin(np.abs(wavelengths - peak))
                actual_wavelength = wavelengths[w_idx]

                max_yvalue = np.max(data_matrix[:, range_mask])
                min_yvalue = np.min(data_matrix[:, range_mask])
                if np.abs(max_yvalue) > np.abs(min_yvalue):
                    ax.plot(
                        actual_wavelength,
                        max_yvalue,
                        "o",
                        color=colors_kinetic[j],
                        markersize=8,
                        markeredgecolor="black",
                        markeredgewidth=1,
                        alpha=0.9,
                    )
                    ax.text(
                        actual_wavelength,
                        max_yvalue + 0.5e-5,  # Offset for visibility
                        f"{peak:.0f} cm⁻¹",
                        fontsize=9,
                        color="black",
                        ha="center",
                        va="bottom",
                    )
                else:
                    ax.plot(
                        actual_wavelength,
                        min_yvalue,
                        "o",
                        color=colors_kinetic[j],
                        markersize=8,
                        markeredgecolor="black",
                        markeredgewidth=1,
                        alpha=0.9,
                    )
                    ax.text(
                        actual_wavelength,
                        min_yvalue,
                        f"{peak:.0f} cm⁻¹",
                        fontsize=12,
                        color="black",
                        ha="center",
                        va="top",
                    )

    ax.set_xlabel("Wavelength (cm⁻¹)", fontsize=12)
    ax.set_ylabel("ΔOD", fontsize=12)
    ax.set_title("Transient IR Spectra at Selected Times", fontsize=14)
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)

    if wavelength_range:
        ax.set_xlim(wavelength_range)

    # Plot 2: Normalized kinetic traces
    ax = axes[1, 1]

    # Select wavelengths to show kinetics
    if kinetic_peaks is None:
        kinetic_peaks = [1400, 1500, 1600]  # Default peaks
        kinetic_ranges = None

    actual_wavelengths = []
    kinetic_traces = []

    for j, peak in enumerate(kinetic_peaks):
        # Determine the range for this peak
        if kinetic_ranges is not None:
            if isinstance(kinetic_ranges, (int, float)):
                peak_range = kinetic_ranges
            elif len(kinetic_ranges) == 1:
                peak_range = kinetic_ranges[0]
            elif j < len(kinetic_ranges):
                peak_range = kinetic_ranges[j]
            else:
                peak_range = kinetic_ranges[
                    -1
                ]  # Use last range if not enough specified
        else:
            peak_range = 0  # Single point

        if peak_range > 0:
            # Average over the range
            range_mask = (wavelengths >= peak - peak_range) & (
                wavelengths <= peak + peak_range
            )
            if np.any(range_mask):
                range_data = data_matrix[:, range_mask]
                kinetic_trace = np.mean(range_data, axis=1)
                label_text = f"{peak:.0f}±{peak_range:.0f} cm⁻¹"
            else:
                # Fallback to single point if range is empty
                w_idx = np.argmin(np.abs(wavelengths - peak))
                kinetic_trace = data_matrix[:, w_idx]
                label_text = f"{wavelengths[w_idx]:.0f} cm⁻¹"
        else:
            # Single point
            w_idx = np.argmin(np.abs(wavelengths - peak))
            kinetic_trace = data_matrix[:, w_idx]
            label_text = f"{wavelengths[w_idx]:.0f} cm⁻¹"

        kinetic_traces.append(kinetic_trace)
        actual_wavelengths.append(label_text)

    # Prepare CSV data for kinetic traces
    kinetic_csv_data = {"Time_Delay_ps": time_delays}
    for i, label in enumerate(actual_wavelengths):
        clean_label = label.replace("±", "pm").replace(" ", "_")
        kinetic_csv_data[f"Raw_Kinetic_Trace_{clean_label}"] = kinetic_traces[i]
        if np.max(np.abs(kinetic_traces[i])) > 0:
            normalized_trace = kinetic_traces[i] / np.max(np.abs(kinetic_traces[i]))
        else:
            normalized_trace = kinetic_traces[i]
        kinetic_csv_data[f"Normalized_Kinetic_Trace_{clean_label}"] = normalized_trace
    
    save_panel_data_to_csv(kinetic_csv_data, figure_name, "Kinetic_Traces", csv_folder=output_folder)

    # Plot normalized kinetic traces
    for i, kinetic_trace in enumerate(kinetic_traces):
        # Normalize to maximum absolute value
        if np.max(np.abs(kinetic_trace)) > 0:
            normalized_trace = kinetic_trace / np.max(np.abs(kinetic_trace))
        else:
            normalized_trace = kinetic_trace

        ax.plot(
            time_delays,
            normalized_trace,
            "o-",
            label=actual_wavelengths[i],
            linewidth=2,
            markersize=4,
            color=colors_kinetic[i],
        )

    ax.set_xlabel("Time Delay (ps)", fontsize=12)
    ax.set_ylabel("Normalized ΔOD", fontsize=12)
    ax.set_title("Normalized Kinetic Traces", fontsize=14)
    ax.set_xscale("symlog")  # Use symlog to handle negative times
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    ax.axhline(y=0, color="black", linestyle="--", alpha=0.5)

    # Plot 3: Raw kinetic traces at specific wavelengths
    ax = axes[0, 1]

    # Plot raw (non-normalized) kinetic traces for comparison
    for i, kinetic_trace in enumerate(kinetic_traces):
        ax.plot(
            time_delays,
            kinetic_trace,
            "o-",
            label=actual_wavelengths[i],
            linewidth=2,
            markersize=4,
            color=colors_kinetic[i],
        )

    ax.set_xlabel("Time Delay (ps)", fontsize=12)
    ax.set_ylabel("ΔOD", fontsize=12)
    ax.set_title("Raw Kinetic Traces", fontsize=14)
    ax.set_xscale("symlog")  # Use symlog to handle negative times
    # ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    ax.axhline(y=0, color="black", linestyle="--", alpha=0.5)

    # Plot 4: Spectral evolution (normalized)
    ax = axes[1, 0]

    # Normalize each spectrum for better visualization
    normalized_data = np.zeros_like(data_matrix)
    for i in range(len(time_delays)):
        spectrum = data_matrix[i, :]
        if np.max(np.abs(spectrum)) > 0:
            normalized_data[i, :] = spectrum / np.max(np.abs(spectrum))
        else:
            normalized_data[i, :] = spectrum

    # Plot every few spectra with offset for clarity
    offset_step = 0.5
    plot_indices = np.linspace(0, len(time_delays) - 1, 10, dtype=int)
    
    # Prepare CSV data for spectral evolution
    evolution_csv_data = {"Wavelength_cm_inv": wavelengths}
    
    for i, idx in enumerate(plot_indices):
        evolution_csv_data[f"Normalized_Spectrum_at_{time_delays[idx]:.1f}_ps"] = normalized_data[idx, :]
        evolution_csv_data[f"Normalized_Spectrum_at_{time_delays[idx]:.1f}_ps_with_offset"] = normalized_data[idx, :] + i * offset_step
        
        offset = i * offset_step
        ax.plot(
            wavelengths,
            normalized_data[idx, :] + offset,
            label=f"{time_delays[idx]:.1f} ps",
            linewidth=1.5,
            alpha=0.8,
        )
    
    save_panel_data_to_csv(evolution_csv_data, figure_name, "Spectral_Evolution_Normalized", csv_folder=output_folder)

    ax.set_xlabel("Wavelength (cm⁻¹)", fontsize=12)
    ax.set_ylabel("Normalized ΔOD (offset)", fontsize=12)
    ax.set_title("Spectral Evolution (Normalized)", fontsize=14)
    ax.legend(fontsize=9, bbox_to_anchor=(1.05, 1), loc="upper left")
    ax.grid(True, alpha=0.3)

    if wavelength_range:
        ax.set_xlim(wavelength_range)

    plt.tight_layout()

    # Save figure in the output folder
    if save_path:
        figure_path = os.path.join(output_folder, os.path.basename(save_path))
        plt.savefig(figure_path, dpi=300, bbox_inches="tight")
        print(f"Figure saved to: {figure_path}")
    
    # Also save with default name
    default_figure_path = os.path.join(output_folder, "transient_ir_overview.png")
    plt.savefig(default_figure_path, dpi=300, bbox_inches="tight")
    print(f"Default figure saved to: {default_figure_path}")
    # plt.show()


def plot_specific_analysis(
    time_delays, wavelengths, data_matrix, time_range=None, wavelength_range=None
):
    """
    Create specific analysis plots for the transient IR data.

    Parameters:
    -----------
    time_delays : array
        Time delays in ps
    wavelengths : array
        Wavelengths in cm-1
    data_matrix : array
        2D array of spectral data
    time_range : tuple, optional
        (min_time, max_time) to filter time delays
    wavelength_range : tuple, optional
        (min_wavelength, max_wavelength) to limit analysis
    """
    # Apply time filtering if specified
    if time_range is not None:
        time_mask = (time_delays >= time_range[0]) & (time_delays <= time_range[1])
        filtered_times = time_delays[time_mask]
        filtered_data = data_matrix[time_mask, :]
    else:
        filtered_times = time_delays
        filtered_data = data_matrix

    # Apply wavelength filtering if specified
    if wavelength_range is not None:
        wave_mask = (wavelengths >= wavelength_range[0]) & (
            wavelengths <= wavelength_range[1]
        )
        filtered_wavelengths = wavelengths[wave_mask]
        filtered_data = filtered_data[:, wave_mask]
    else:
        filtered_wavelengths = wavelengths
    
    # Create output folder for figures and CSV files
    output_folder = "transient_ir_figures"
    if not os.path.exists(output_folder):
        os.makedirs(output_folder)
        print(f"Created folder: {output_folder}")
        
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    # Plot 1: Early time dynamics
    ax = axes[0]
    early_indices = filtered_times <= 1  # First 1 ps
    early_times = filtered_times[early_indices]
    early_data = filtered_data[early_indices, :]

    # Prepare CSV data for early time dynamics
    early_csv_data = {"Wavelength_cm_inv": filtered_wavelengths}
    
    if len(early_times) > 0:
        colors = plt.cm.plasma(np.linspace(0, 1, len(early_times)))
        for i, t in enumerate(early_times):
            early_csv_data[f"Early_Spectrum_at_{t:.1f}_ps"] = early_data[i, :]
            ax.plot(
                filtered_wavelengths,
                early_data[i, :],
                color=colors[i],
                label=f"{t:.1f} ps",
                linewidth=1.5,
            )
    
    save_panel_data_to_csv(early_csv_data, "specific_analysis", "Early_Time_Dynamics", csv_folder=output_folder)

    ax.set_xlabel("Wavelength (cm⁻¹)", fontsize=12)
    ax.set_ylabel("ΔOD", fontsize=12)
    ax.set_title("Early Time Dynamics (≤ 1 ps)", fontsize=14)
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)

    # Plot 2: Ground state bleach region (around 1400 cm-1)
    ax = axes[1]
    bleach_range = (filtered_wavelengths >= 1350) & (filtered_wavelengths <= 1450)
    
    # Prepare CSV data for bleach region
    bleach_csv_data = {}
    
    if np.any(bleach_range):
        bleach_wavelengths = filtered_wavelengths[bleach_range]
        bleach_data = filtered_data[:, bleach_range]
        
        bleach_csv_data["Wavelength_cm_inv"] = bleach_wavelengths

        # Plot a few representative times
        plot_indices = np.linspace(0, len(filtered_times) - 1, 5, dtype=int)
        for i, idx in enumerate(plot_indices):
            if idx < len(filtered_times):
                bleach_csv_data[f"Bleach_Spectrum_at_{filtered_times[idx]:.1f}_ps"] = bleach_data[idx, :]
                ax.plot(
                    bleach_wavelengths,
                    bleach_data[idx, :],
                    "o-",
                    label=f"{filtered_times[idx]:.1f} ps",
                    linewidth=2,
                    markersize=4,
                )
    
    save_panel_data_to_csv(bleach_csv_data, "specific_analysis", "Ground_State_Bleach_Region", csv_folder=output_folder)

    ax.set_xlabel("Wavelength (cm⁻¹)", fontsize=12)
    ax.set_ylabel("ΔOD", fontsize=12)
    ax.set_title("Ground State Bleach Region", fontsize=14)
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)

    # Plot 3: Excited state absorption region (around 1570 cm-1)
    ax = axes[2]
    esa_range = (filtered_wavelengths >= 1520) & (filtered_wavelengths <= 1620)
    
    # Prepare CSV data for ESA region
    esa_csv_data = {}
    
    if np.any(esa_range):
        esa_wavelengths = filtered_wavelengths[esa_range]
        esa_data = filtered_data[:, esa_range]
        
        esa_csv_data["Wavelength_cm_inv"] = esa_wavelengths

        plot_indices = np.linspace(0, len(filtered_times) - 1, 5, dtype=int)
        for i, idx in enumerate(plot_indices):
            if idx < len(filtered_times):
                esa_csv_data[f"ESA_Spectrum_at_{filtered_times[idx]:.1f}_ps"] = esa_data[idx, :]
                ax.plot(
                    esa_wavelengths,
                    esa_data[idx, :],
                    "o-",
                    label=f"{filtered_times[idx]:.1f} ps",
                    linewidth=2,
                    markersize=4,
                )
    
    save_panel_data_to_csv(esa_csv_data, "specific_analysis", "Excited_State_Absorption_Region", csv_folder=output_folder)

    ax.set_xlabel("Wavelength (cm⁻¹)", fontsize=12)
    ax.set_ylabel("ΔOD", fontsize=12)
    ax.set_title("Excited State Absorption Region", fontsize=14)
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    
    # Save figure in the output folder
    specific_analysis_path = os.path.join(output_folder, "specific_analysis_plots.png")
    plt.savefig(specific_analysis_path, dpi=300)
    print(f"Specific analysis figure saved to: {specific_analysis_path}")
    plt.show()


def main():
    """Main function to run the analysis."""
    # File path
    filepath = r"C:\one_drive_epfl\OneDrive - epfl.ch\IDTBT_work\IRspectrumELI\calcresults\kinetic_model\analysing_film_data\IDTBT_HMW_film_bckg_sub_1.csv"

    # USER CUSTOMIZATION SECTION
    # =========================

    # Time range to analyze (ps) - set to None to use all data
    time_range = (0, 3000)  # Example: from -100 ps to 50 ps
    # time_range = None  # Uncomment to use all time points

    # Wavelength range for main plots (cm-1) - set to None for full range
    wavelength_range = (1250, 1650)  # Example: 1200-1650 cm-1 region
    # wavelength_range = None  # Uncomment to use full wavelength range

    # Specific peaks to show kinetic traces for (cm-1)
    kinetic_peaks = [
        1260,
        1360,
        1394,
        1291,
        1334,
        1375,
        1525,
        1575,
    ]  # GS bleach, polaron, baselines
    kinetic_ranges = [2, 2, 2, 2, 3, 2, 2, 3]  # ±5, ±10, ±3, ±8, ±6 cm-1 around each peak
    # kinetic_peaks = [1400, 1500, 1600]  # Default peaks

    # Selected time delays to show individual spectra (ps)
    selected_times = [ 0,0.3,1, 10, 50, 100, 500, 1000]  # Specific times
    # selected_times = None  # Let the code auto-select times

    # =========================

    try:
        # Read the data
        print("Reading transient IR data...")
        time_delays, wavelengths, data_matrix = read_transient_ir_data(filepath)

        print(f"Data shape: {data_matrix.shape}")
        print(f"Time range: {time_delays.min():.1f} to {time_delays.max():.1f} ps")
        print(
            f"Wavelength range: {wavelengths.min():.1f} to {wavelengths.max():.1f} cm⁻¹"
        )

        # Apply time filtering if specified
        if time_range is not None:
            time_mask = (time_delays >= time_range[0]) & (time_delays <= time_range[1])
            time_delays = time_delays[time_mask]
            data_matrix = data_matrix[time_mask, :]
            print(
                f"Filtered time range: {time_delays.min():.1f} to {time_delays.max():.1f} ps"
            )
            print(f"Number of time points: {len(time_delays)}")

        # Apply wavelength filtering if specified for analysis
        analysis_wavelength_range = wavelength_range
        if analysis_wavelength_range is not None:
            wave_mask = (wavelengths >= analysis_wavelength_range[0]) & (
                wavelengths <= analysis_wavelength_range[1]
            )
            analysis_wavelengths = wavelengths[wave_mask]
            print(
                f"Analysis wavelength range: {analysis_wavelengths.min():.1f} to {analysis_wavelengths.max():.1f} cm⁻¹"
            )

        # Create comprehensive plots
        print("\nCreating comprehensive plots...")
        print(f"Using wavelength range: {wavelength_range}")
        print(f"Using kinetic peaks: {kinetic_peaks} cm⁻¹")
        print(f"Using kinetic ranges: {kinetic_ranges} cm⁻¹")
        print(f"Using selected times: {selected_times} ps")

        plot_transient_ir_spectra(
            time_delays,
            wavelengths,
            data_matrix,
            selected_times=selected_times,
            wavelength_range=wavelength_range,
            kinetic_peaks=kinetic_peaks,
            kinetic_ranges=kinetic_ranges,
            save_path="transient_ir_overview.png",
        )

        # Create specific analysis plots
        print("\nCreating specific analysis plots...")
        plot_specific_analysis(time_delays, wavelengths, data_matrix,
                            time_range=time_range,
                           wavelength_range=wavelength_range)

        print("\nAnalysis complete!")

    except Exception as e:
        print(f"Error: {e}")
        print("Please check the file path and format.")


if __name__ == "__main__":
    main()
