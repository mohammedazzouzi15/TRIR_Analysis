import numpy as np
import pandas as pd
import os
from trir_analysis.AnalysisConfig import AnalysisConfig
from trir_analysis.CSVExporter import CSVExporter
from trir_analysis.three_state_kinetic_model import ThreeStateKineticModel
from trir_analysis.plot_transient_ir import (
    read_transient_ir_data,
    plot_transient_ir_spectra,
)
from trir_analysis.plots import plot_kinetic_comparison


def extract_kinetic_traces(
    time_delays, wavelengths, data_matrix, kinetic_peaks, kinetic_ranges=None
):
    """
    Extract kinetic traces at specified wavelengths with optional averaging.

    Parameters:
    -----------
    time_delays : array
        Time delays in ps
    wavelengths : array
        Wavelengths in cm-1
    data_matrix : array
        2D array of spectral data [n_times x n_wavelengths]
    kinetic_peaks : list
        Central wavelengths (cm-1) to extract kinetic traces
    kinetic_ranges : list, optional
        Ranges (+/-) around each peak for averaging (cm-1)

    Returns:
    --------
    extracted_wavelengths : array
        Actual wavelengths used for extraction
    kinetic_data : array
        Kinetic traces [n_times x n_peaks]
    """
    kinetic_traces = []
    extracted_wavelengths = []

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
                peak_range = kinetic_ranges[-1]
        else:
            peak_range = 0

        if peak_range > 0:
            # Average over the range
            range_mask = (wavelengths >= peak - peak_range) & (
                wavelengths <= peak + peak_range
            )
            if np.any(range_mask):
                range_data = data_matrix[:, range_mask]
                kinetic_trace = np.mean(range_data, axis=1)
                extracted_wavelengths.append(f"{peak:.0f}±{peak_range:.0f}")
            else:
                # Fallback to single point
                w_idx = np.argmin(np.abs(wavelengths - peak))
                kinetic_trace = data_matrix[:, w_idx]
                extracted_wavelengths.append(f"{wavelengths[w_idx]:.0f}")
        else:
            # Single point
            w_idx = np.argmin(np.abs(wavelengths - peak))
            kinetic_trace = data_matrix[:, w_idx]
            extracted_wavelengths.append(f"{wavelengths[w_idx]:.0f}")

        kinetic_traces.append(kinetic_trace)

    return np.array(extracted_wavelengths), np.array(kinetic_traces).T


class KineticAnalyzer:
    """Main class for running kinetic analysis."""

    def __init__(self, config: AnalysisConfig):
        self.config = config
        self.exporter = CSVExporter(config.output_folder)
        self._ensure_output_folder()

    def _ensure_output_folder(self):
        """Create output folder if it doesn't exist."""
        if not os.path.exists(self.config.output_folder):
            os.makedirs(self.config.output_folder)
            print(f"Created output folder: {self.config.output_folder}")

    def run_analysis(self) -> bool:
        """Run complete kinetic analysis workflow."""
        try:
            print(f"Starting analysis with output folder: {self.config.output_folder}")

            # Load and filter data
            time_delays, wavelengths, data_matrix = self._load_and_filter_data()

            # Save data information
            self.exporter.save_data_info(
                time_delays, wavelengths, data_matrix, self.config.data_filepath
            )

            # Create overview plots
            if not self.config.skip_plots:
                self._create_overview_plots(time_delays, wavelengths, data_matrix)

            # Extract kinetic traces and fit model
            kinetic_data, wavelength_labels = self._extract_kinetic_traces(
                time_delays, wavelengths, data_matrix
            )
            # add kinetic_data
            if self.config.add_background_data:
                for baseline_name, baseline_path in self.config.baseline_paths.items():
                    csv_baseline = pd.read_csv(baseline_path)
                    kinetic_data_baseline = np.interp(
                        time_delays,
                        csv_baseline["time(fs)"],
                        csv_baseline["signal"],
                    )
                    # Append the interpolated data to the numpy array
                    kinetic_data = np.append(
                        kinetic_data,
                        kinetic_data_baseline.reshape(-1, 1),
                        axis=1,
                    )
                    baseline_peak = (
                        os.path.basename(baseline_path)
                        .split("baseline")[-1]
                        .split(".csv")[0]
                    )
                    wavelength_labels = np.append(
                        wavelength_labels, [baseline_peak], axis=0
                    )
                    
                    self.config.kinetic_peaks.append(int(baseline_peak))
                    self.config.amplitude_bounds[f"A_EX({baseline_peak})"] = (0, 1)
                    self.config.amplitude_bounds[f"A_P({baseline_peak})"] = (0, 1)
                    self.config.amplitude_bounds[f"A_GS({baseline_peak})"] = (0, 1)


            # Initialize and run model
            model = ThreeStateKineticModel(
                self.config.kinetic_peaks,
                time_delays,
                fit_results_directory=self.config.fit_results_directory,
                fit_results_file=self.config.fit_results_file,
            )
            fit_result = self._run_model_fitting(model, kinetic_data)

            if fit_result["success"]:
                self._save_results(
                    fit_result, model, kinetic_data, wavelength_labels, time_delays
                )
                self._print_summary(fit_result)
                return True
            else:
                print("❌ Model fitting failed!")
                return False

        except Exception as e:
            print(f"❌ Analysis failed: {e}")
            import traceback

            traceback.print_exc()
            return False

    def _load_and_filter_data(self):
        """Load and filter experimental data."""
        print("Loading and filtering data...")
        time_delays, wavelengths, data_matrix = read_transient_ir_data(
            self.config.data_filepath
        )
        data_matrix *= 1e4  # Scale factor

        # Apply time filtering
        if self.config.time_range:
            time_mask = (time_delays >= self.config.time_range[0]) & (
                time_delays <= self.config.time_range[1]
            )
            time_delays = time_delays[time_mask]
            data_matrix = data_matrix[time_mask, :]

        # Apply wavelength filtering
        if self.config.wavelength_range:
            wave_mask = (wavelengths >= self.config.wavelength_range[0]) & (
                wavelengths <= self.config.wavelength_range[1]
            )
            wavelengths = wavelengths[wave_mask]
            data_matrix = data_matrix[:, wave_mask]

        print(f"✓ Data shape: {data_matrix.shape}")
        return time_delays, wavelengths, data_matrix

    def _create_overview_plots(self, time_delays, wavelengths, data_matrix):
        """Create overview plots."""
        print("Creating overview plots...")
        save_path = os.path.join(
            self.config.output_folder, "raw_transient_ir_overview.png"
        )
        plot_transient_ir_spectra(
            time_delays,
            wavelengths,
            data_matrix,
            selected_times=self.config.selected_times,
            wavelength_range=self.config.wavelength_range,
            kinetic_peaks=self.config.kinetic_peaks,
            kinetic_ranges=self.config.kinetic_ranges,
            save_path=save_path,
        )

    def _extract_kinetic_traces(self, time_delays, wavelengths, data_matrix):
        """Extract kinetic traces for model fitting."""
        print("Extracting kinetic traces...")
        wavelength_labels, kinetic_data = extract_kinetic_traces(
            time_delays,
            wavelengths,
            data_matrix,
            self.config.kinetic_peaks,
            self.config.kinetic_ranges,
        )
        print(f"✓ Extracted {kinetic_data.shape[1]} traces")
        return kinetic_data, wavelength_labels

    def _run_model_fitting(self, model, kinetic_data):
        """Run model fitting."""
        print("Fitting kinetic model...")

        if self.config.test_mode:
            self._run_test_mode(model)

        fit_kwargs = {
            "method": self.config.fitting_method,
            "amplitude_bounds": self.config.amplitude_bounds,
            "maxiter": self.config.max_iterations,
            "fit_kinetics": self.config.fit_kinetics,
            "sampling_method": "grid",
            "n_samples_per_param": 20,
        }

        if self.config.fit_kinetics:
            fit_kwargs["rate_bounds"] = self.config.rate_bounds
        else:
            fit_kwargs["fixed_rate_constants"] = self.config.fixed_rates
        # fit_kwargs["rate_bounds"] = self.config.rate_bounds
        return model.fit_model(kinetic_data, **fit_kwargs)

    def _run_test_mode(self, model):
        """Run test mode evaluation."""
        print("Running test mode...")
        model.test_model(**self.config.test_rates, plot_results=True)

        response = input("Proceed with fitting? (y/n): ").lower().strip()
        if response != "y":
            raise ValueError("Fitting cancelled by user")

    def _save_results(
        self, fit_result, model, kinetic_data, wavelength_labels, time_delays
    ):
        """Save all analysis results."""
        print("Saving results...")

        # Save model summary
        self.exporter.save_model_summary(fit_result, model, self.config)

        # Create detailed plots with CSV export
        detailed_path = os.path.join(
            self.config.output_folder, "three_state_model_detailed.png"
        )
        model.plot_results(kinetic_data, save_path=detailed_path)

        # Create comparison plots
        comparison_path = os.path.join(
            self.config.output_folder, "kinetic_comparison.png"
        )
        plot_kinetic_comparison(
            time_delays,
            kinetic_data,
            model.fitted_spectra,
            wavelength_labels,
            fit_result,
            model,
            comparison_path,
            self.exporter,
        )

    def _print_summary(self, fit_result):
        """Print analysis summary."""
        print("\n" + "=" * 60)
        print("THREE-STATE KINETIC MODEL RESULTS")
        print("=" * 60)
        print(f"✓ Output folder: {self.config.output_folder}")
        print(f"✓ Chi-squared: {fit_result['chi_squared']:.2e}")
        print(f"✓ τ_EX→GS: {1 / fit_result['k_1']:.1f} ps")
        print(f"✓ τ_EX→P: {1 / fit_result['k2']:.1f} ps")
        print(f"✓ τ_P→EX: {1 / fit_result['k3']:.1f} ps")
        print(f"✓ τ_P→GS: {1 / fit_result['k_2']:.1f} ps")
        branching = fit_result["k2"] / (fit_result["k_1"] + fit_result["k2"])
        print(f"✓ Branching ratio (EX→P): {branching:.1%}")
        print("=" * 60)
