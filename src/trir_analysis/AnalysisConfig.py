import pandas as pd
import os
import yaml
from dataclasses import dataclass
from typing import List, Tuple, Dict, Optional
from pathlib import Path


@dataclass
class AnalysisConfig:
    """Configuration class for kinetic analysis parameters."""

    # File paths
    data_filepath: str
    output_folder: str = "analysis_results"
    fit_results_directory: str = "sampling_output"
    fit_results_file: str = "fit_results.txt"

    # Data filtering
    time_range: Tuple[float, float] = (0, 3000)
    wavelength_range: Tuple[float, float] = (1250, 1650)

    # Kinetic analysis wavelengths
    kinetic_peaks: Optional[List[float]] = None
    kinetic_ranges: Optional[List[float]] = None

    # Model parameters
    test_mode: bool = False
    skip_plots: bool = False
    fit_kinetics: bool = False

    # Fitting parameters
    fitting_method: str = "differential_evolution"
    rate_bounds: Optional[Dict[str, Tuple[float, float]]] = (
        None  # e.g., {"k_1": (1e-6, 1.0)}
    )
    amplitude_bounds: Optional[Dict[str, Tuple[float, float]]] = (
        None  # e.g., {"A_GS(1200)": (-1.0, 1.0)}
    )
    max_iterations: int = 1000

    # Fixed rate constants (used when fit_kinetics=False)
    fixed_rates: Optional[Dict[str, float]] = None

    # Test parameters
    test_rates: Optional[Dict[str, float]] = None

    # Plot options
    selected_times: Optional[List[float]] = None

    # backgound data file path
    add_background_data: bool = False
    baseline_paths: Optional[Dict[str, str]] = None
    baseline_peak_wavelengths: Optional[Dict[str, float]] = None


    def __post_init__(self):
        """Set default values for optional parameters."""
        if self.kinetic_peaks is None:
            self.kinetic_peaks = [1260, 1360, 1394, 1291, 1334, 1375, 1525, 1575]
        

        if self.kinetic_ranges is None:
            self.kinetic_ranges = [2, 2, 2, 2, 3, 2, 2, 3]

        if self.selected_times is None:
            self.selected_times = [0, 1, 10, 50, 100, 500, 1000]

        if self.test_rates is None:
            self.test_rates = {"k_1": 1 / 1000, "k2": 1 / 4, "k3": 1 / 5, "k_2": 1 / 5}
        fit_results_directory = "sampling_output"
        fit_results_file = "fit_results.txt"
        self.file_path = os.path.join(fit_results_directory, fit_results_file)
        if os.path.exists(self.file_path):
            df = pd.read_csv(self.file_path)  # Read with header
            lowest_chi = df[" chi_squared"].min()
            df_filtered = df[df[" chi_squared"] < lowest_chi * 1.01]
            k_1 = df_filtered["k1"].sample().values[0]
            k_2 = df_filtered[" k_2"].sample().values[0]
            k3 = df_filtered[" k3"].sample().values[0]
            k2 = df_filtered[" k2"].sample().values[0]
        if self.fixed_rates is None:
            self.fixed_rates = {
                "k_1": 1 / 3000,
                "k2": 1 / 4,
                "k3": 1 / 20,
                "k_2": 1 / 860,
            }
            if os.path.exists(self.file_path):
                self.fixed_rates = {"k_1": k_1, "k2": k2, "k3": k3, "k_2": k_2}
        self.rate_bounds = {
            "k_1": (1 / 10000, 1 / 100),
            "k2": (1 / 100, 10),
            "k3": (1 / 200, 1 / 10),
            "k_2": (1 / 10000, 1 / 100),
        }
        n_peaks = len(self.kinetic_peaks)
        self.amplitude_bounds = {}
        # example amplitude_bounds={"A_GS(1200)": (-1.0, 1.0), "A_EX(1200)": (-1.0, 1.0), "A_P(1200)": (-1.0, 1.0)},
        for peaks in self.kinetic_peaks:
            self.amplitude_bounds[f"A_GS({peaks})"] = (0, 1)
            self.amplitude_bounds[f"A_EX({peaks})"] = (0, 1)
            self.amplitude_bounds[f"A_P({peaks})"] = (0, 1)

        # Set specific bounds for certain peaks
        bounds_map = {
            f"A_GS({self.kinetic_peaks[3]})": (0, 0.15),
            f"A_GS({self.kinetic_peaks[4]})": (0, 0.001),
            f"A_EX({self.kinetic_peaks[2]})": (0, 0.001),
            f"A_P({self.kinetic_peaks[0]})": (0, 0.001),
            f"A_P({self.kinetic_peaks[1]})": (0, 0.001),
            f"A_GS({self.kinetic_peaks[6]})": (0, 0.05),
            f"A_GS({self.kinetic_peaks[7]})": (0, 0.001),
            f"A_GS({self.kinetic_peaks[5]})": (0, 0.001),
        }
        for key, bound in bounds_map.items():
            self.amplitude_bounds[key] = bound

        

    @classmethod
    def from_yaml(cls, yaml_path: str) -> "AnalysisConfig":
        """
        Load configuration from a YAML file.

        Args:
            yaml_path: Path to the YAML configuration file

        Returns:
            AnalysisConfig: Configured instance
        """
        yaml_file = Path(yaml_path)
        if not yaml_file.exists():
            raise FileNotFoundError(f"Configuration file not found: {yaml_file}")

        with open(yaml_file, "r", encoding="utf-8") as f:
            config_data = yaml.safe_load(f)

        # Extract and flatten the nested YAML structure
        config_kwargs = {}

        # File paths
        if "file_paths" in config_data:
            config_kwargs["data_filepath"] = config_data["file_paths"]["data_filepath"]
            config_kwargs["output_folder"] = config_data["file_paths"]["output_folder"]
            config_kwargs["fit_results_directory"] = config_data["file_paths"]["fit_results_directory"]
            config_kwargs["fit_results_file"] = config_data["file_paths"]["fit_results_file"]

        # Data filtering
        if "data_filtering" in config_data:
            config_kwargs["time_range"] = tuple(
                config_data["data_filtering"]["time_range"]
            )
            config_kwargs["wavelength_range"] = tuple(
                config_data["data_filtering"]["wavelength_range"]
            )

        # Kinetic analysis
        if "kinetic_analysis" in config_data:
            ka = config_data["kinetic_analysis"]
            config_kwargs["kinetic_peaks"] = ka.get("peaks")
            config_kwargs["kinetic_ranges"] = ka.get("ranges")
            config_kwargs["selected_times"] = ka.get("selected_times")

        # Model parameters
        if "model" in config_data:
            model = config_data["model"]
            config_kwargs["test_mode"] = model.get("test_mode", False)
            config_kwargs["skip_plots"] = model.get("skip_plots", False)
            config_kwargs["fit_kinetics"] = model.get("fit_kinetics", False)

        # Fitting parameters
        if "fitting" in config_data:
            fitting = config_data["fitting"]
            config_kwargs["fitting_method"] = fitting.get(
                "method", "differential_evolution"
            )
            config_kwargs["max_iterations"] = fitting.get("max_iterations", 1000)

            # Convert rate bounds from list to tuple format
            if "rate_bounds" in fitting:
                rate_bounds = {}
                for key, bounds in fitting["rate_bounds"].items():
                    rate_bounds[key] = tuple(bounds)
                config_kwargs["rate_bounds"] = rate_bounds

            # Convert amplitude bounds from list to tuple format
            if "amplitude_bounds" in fitting:
                amp_bounds = {}
                for key, bounds in fitting["amplitude_bounds"].items():
                    amp_bounds[key] = tuple(bounds)
                config_kwargs["amplitude_bounds"] = amp_bounds

        # Fixed rates
        if "fixed_rates" in config_data:
            config_kwargs["fixed_rates"] = config_data["fixed_rates"]

        # Test rates
        if "test_rates" in config_data:
            config_kwargs["test_rates"] = config_data["test_rates"]

        if "baseline" in config_data:
            baseline = config_data["baseline"]
            config_kwargs["add_background_data"] = baseline.get("add_background_data", False)
            config_kwargs["baseline_paths"] = baseline.get("baseline_paths", None)
            config_kwargs["baseline_peak_wavelengths"] = baseline.get("baseline_peak_wavelengths", None)

        return cls(**config_kwargs)

    def to_yaml(self, yaml_path: str) -> None:
        """
        Save current configuration to a YAML file.

        Args:
            yaml_path: Path where to save the YAML configuration file
        """
        config_data = {
            "file_paths": {
                "data_filepath": self.data_filepath,
                "output_folder": self.output_folder,
            },
            "data_filtering": {
                "time_range": list(self.time_range),
                "wavelength_range": list(self.wavelength_range),
            },
            "kinetic_analysis": {
                "peaks": self.kinetic_peaks,
                "ranges": self.kinetic_ranges,
                "selected_times": self.selected_times,
            },
            "model": {
                "test_mode": self.test_mode,
                "skip_plots": self.skip_plots,
                "fit_kinetics": self.fit_kinetics,
            },
            "fitting": {
                "method": self.fitting_method,
                "max_iterations": self.max_iterations,
                "rate_bounds": {
                    k: list(v) for k, v in (self.rate_bounds or {}).items()
                },
                "amplitude_bounds": {
                    k: list(v) for k, v in (self.amplitude_bounds or {}).items()
                },
            },
            "fixed_rates": self.fixed_rates,
            "test_rates": self.test_rates,
        }

        yaml_file = Path(yaml_path)
        yaml_file.parent.mkdir(parents=True, exist_ok=True)

        with open(yaml_file, "w", encoding="utf-8") as f:
            yaml.dump(config_data, f, default_flow_style=False, indent=2)
