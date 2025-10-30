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

import logging

from pathlib import Path
import argparse

from trir_analysis.AnalysisConfig import AnalysisConfig
from trir_analysis.plot_exp_results import (
    read_transient_ir_data,
    plot_transient_ir_spectra,
    plot_specific_analysis,
)


# Create log directory if it doesn't exist
log_dir = Path("transient_ir_figures")
log_dir.mkdir(exist_ok=True)

# Configure logging with proper path
log_file = log_dir / "log_file.txt"

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    handlers=[
        logging.FileHandler(log_file, mode='w', encoding='utf-8'),
        logging.StreamHandler(),
    ],
)
logger = logging.getLogger(__name__)

from trir_analysis.AnalysisConfig import AnalysisConfig
from trir_analysis.plot_exp_results import (
    read_transient_ir_data,
    plot_transient_ir_spectra,
    plot_specific_analysis,
)

def main():
    """Main function to run the analysis."""

    # Parse command line arguments
    parser = argparse.ArgumentParser(
        description="Run TRIR analysis with YAML configuration"
    )
    parser.add_argument(
        "config",
        nargs="?",
        default="config/Generate_fit_plots.yaml",
        help="Path to YAML configuration file",
    )

    args = parser.parse_args()
    config_path = Path(args.config)

    logger.info("=== TRIR Analysis with YAML Configuration ===")
    logger.info(f"Configuration file: {config_path}")

    # Load configuration from YAML
    try:
        config = AnalysisConfig.from_yaml(str(config_path))
        logger.info("✓ Configuration loaded successfully!")
    except FileNotFoundError:
        logger.error(f"✗ Error: Configuration file not found: {config_path}")
        logger.error("Please check the file path and try again.")
        return 1
    except Exception as e:
        logger.error(f"✗ Error loading configuration: {e}")
        return 1
    # File path
    filepath = (
        config.data_filepath
    )  # r"experimental_data\IDTBT_HMW_film_bckg_sub_1.csv"

    # USER CUSTOMIZATION SECTION
    # =========================

    # Time range to analyze (ps) - set to None to use all data
    time_range = config.time_range  # Example: (-100, 50) ps
    # time_range = None  # Uncomment to use all time points

    # Wavelength range for main plots (cm-1) - set to None for full range
    wavelength_range = config.wavelength_range  # Example: (1250, 1650) cm-1
    # wavelength_range = None  # Uncomment to use full wavelength range

    # Specific peaks to show kinetic traces for (cm-1)
    kinetic_peaks = config.kinetic_peaks  # Example: [1260, 1360, 1394, ...]
    kinetic_ranges = (
        config.kinetic_ranges
    )  # Example: [2, 2, 2, ...]  # ±5, ±10, ±3, ±8, ±6 cm-1 around each peak
    # kinetic_peaks = [1400, 1500, 1600]  # Default peaks

    # Selected time delays to show individual spectra (ps)
    selected_times = (
        config.selected_times
    )  # Example: [0, 0.3, 1, 10, 50, 100, 500, 1000]
    # selected_times = None  # Let the code auto-select times

    # =========================

    try:
        # Read the data
        logger.info("Reading transient IR data...")
        time_delays, wavelengths, data_matrix = read_transient_ir_data(filepath)

        logger.info(f"Data shape: {data_matrix.shape}")
        logger.info(
            f"Time range: {time_delays.min():.1f} to {time_delays.max():.1f} ps"
        )
        logger.info(
            f"Wavelength range: {wavelengths.min():.1f} to {wavelengths.max():.1f} cm⁻¹"
        )

        # Apply time filtering if specified
        if time_range is not None:
            time_mask = (time_delays >= time_range[0]) & (time_delays <= time_range[1])
            time_delays = time_delays[time_mask]
            data_matrix = data_matrix[time_mask, :]
            logger.info(
                f"Filtered time range: {time_delays.min():.1f} to {time_delays.max():.1f} ps"
            )
            logger.info(f"Number of time points: {len(time_delays)}")

        # Apply wavelength filtering if specified for analysis
        analysis_wavelength_range = wavelength_range
        if analysis_wavelength_range is not None:
            wave_mask = (wavelengths >= analysis_wavelength_range[0]) & (
                wavelengths <= analysis_wavelength_range[1]
            )
            analysis_wavelengths = wavelengths[wave_mask]
            logger.info(
                f"Analysis wavelength range: {analysis_wavelengths.min():.1f} to {analysis_wavelengths.max():.1f} cm⁻¹"
            )

        # Create comprehensive plots
        logger.info("\nCreating comprehensive plots...")
        logger.info(f"Using wavelength range: {wavelength_range}")
        logger.info(f"Using kinetic peaks: {kinetic_peaks} cm⁻¹")
        logger.info(f"Using kinetic ranges: {kinetic_ranges} cm⁻¹")
        logger.info(f"Using selected times: {selected_times} ps")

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
        logger.info("\nCreating specific analysis plots...")
        plot_specific_analysis(
            time_delays,
            wavelengths,
            data_matrix,
            time_range=time_range,
            wavelength_range=wavelength_range,
        )

        logger.info("\nAnalysis complete!")

    except Exception as e:
        logger.error(f"Error: {e}")
        logger.error("Please check the file path and format.")


if __name__ == "__main__":
    main()
