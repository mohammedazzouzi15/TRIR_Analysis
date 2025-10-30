import numpy as np
import pandas as pd
import os
from typing import List, Dict
from trir_analysis.AnalysisConfig import AnalysisConfig


class CSVExporter:
    """Handles all CSV export functionality."""

    def __init__(self, output_folder: str):
        self.csv_folder = os.path.join(output_folder, "csv_data")
        self._ensure_folder_exists()

    def _ensure_folder_exists(self):
        """Create CSV folder if it doesn't exist."""
        if not os.path.exists(self.csv_folder):
            os.makedirs(self.csv_folder)
            print(f"Created CSV folder: {self.csv_folder}")

    def _clean_filename(self, name: str) -> str:
        """Clean string for use in filename."""
        return (
            name.replace(" ", "_")
            .replace("(", "")
            .replace(")", "")
            .replace("=", "eq")
            .replace("²", "2")
            .replace("⁻¹", "inv")
            .replace("cm", "cm")
            .replace("°", "deg")
        )

    def save_panel_data(self, data_dict: Dict, figure_name: str, panel_title: str):
        """Save panel data to CSV file."""
        clean_title = self._clean_filename(panel_title)
        filename = f"{figure_name}_{clean_title}.csv"
        filepath = os.path.join(self.csv_folder, filename)

        df = pd.DataFrame(data_dict)
        df.to_csv(filepath, index=False)
        print(f"Saved: {filename}")

    def save_model_summary(self, fit_result: Dict, model, config: AnalysisConfig):
        """Save comprehensive model summary."""
        summary_data = self._prepare_summary_data(fit_result, model, config)
        df = pd.DataFrame(summary_data, columns=["Property", "Value"])

        filepath = os.path.join(self.csv_folder, "model_summary.csv")
        df.to_csv(filepath, index=False)
        print("Saved: model_summary.csv")

        # Save detailed amplitudes if available
        if fit_result["success"] and hasattr(model, "fitted_params"):
            self._save_amplitudes(model.fitted_params["amplitudes"], config)

    def save_data_info(self, time_delays, wavelengths, data_matrix, filepath: str):
        """Save experimental data information."""
        info_data = [
            ["Original_Data_File", os.path.basename(filepath)],
            ["Data_Shape", f"{data_matrix.shape[0]} x {data_matrix.shape[1]}"],
            ["Time_Range_ps", f"{time_delays.min():.2f} to {time_delays.max():.2f}"],
            [
                "Wavelength_Range_cm_inv",
                f"{wavelengths.min():.1f} to {wavelengths.max():.1f}",
            ],
            ["Max_Signal", f"{np.max(data_matrix):.6e}"],
            ["Min_Signal", f"{np.min(data_matrix):.6e}"],
        ]

        df = pd.DataFrame(info_data, columns=["Property", "Value"])
        filepath_csv = os.path.join(self.csv_folder, "data_info.csv")
        df.to_csv(filepath_csv, index=False)
        print("Saved: data_info.csv")

    def _prepare_summary_data(
        self, fit_result: Dict, model, config: AnalysisConfig
    ) -> List:
        """Prepare model summary data."""
        data = [
            ["Model_Type", "Three-State Kinetic Model"],
            ["Fit_Success", str(fit_result["success"])],
            ["Analysis_Folder", config.output_folder],
        ]

        if fit_result["success"]:
            data.extend(
                [
                    ["Chi_Squared", f"{fit_result['chi_squared']:.6e}"],
                    ["k_minus1_ps_inv", f"{fit_result['k_1']:.6f}"],
                    ["k2_ps_inv", f"{fit_result['k2']:.6f}"],
                    ["k3_ps_inv", f"{fit_result['k3']:.6f}"],
                    ["tau_EX_to_GS_ps", f"{1 / fit_result['k_1']:.2f}"],
                    ["tau_EX_to_P_ps", f"{1 / fit_result['k2']:.2f}"],
                    ["tau_P_to_GS_ps", f"{1 / fit_result['k3']:.2f}"],
                    [
                        "Branching_Ratio_EX_to_P",
                        f"{fit_result['k2'] / (fit_result['k_1'] + fit_result['k2']):.4f}",
                    ],
                ]
            )

        return data

    def _save_amplitudes(self, amplitudes, config: AnalysisConfig):
        """Save detailed amplitude data."""
        data = {
            "Wavelength_cm_inv": config.kinetic_peaks,
            "A_GS": [amp[0] for amp in amplitudes],
            "A_EX": [amp[1] for amp in amplitudes],
            "A_P": [amp[2] for amp in amplitudes],
        }

        df = pd.DataFrame(data)
        filepath = os.path.join(self.csv_folder, "amplitudes_detailed.csv")
        df.to_csv(filepath, index=False)
        print("Saved: amplitudes_detailed.csv")
