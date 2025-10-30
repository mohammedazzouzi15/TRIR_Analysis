"""
Interface script to run three-state kinetic model analysis on transient IR data.

This script provides a complete analysis workflow for transient IR spectroscopy data
using a three-state kinetic model (Ground State ⇌ Exciton → Polaron → Ground State).

Usage:
1. Configure analysis parameters in the main() function
2. Run the script to load data, visualize kinetics, and fit the model
3. Results are saved as figures and CSV files in the specified output folder
"""

import os
import argparse
from pathlib import Path

from trir_analysis.KineticAnalyzer import KineticAnalyzer
from trir_analysis.AnalysisConfig import AnalysisConfig


def main():
    """Main function with simplified, configurable analysis."""

    # =========================
    # CONFIGURATION SECTION
    # =========================

    # Example configurations for different analysis conditions

    # Parse command line arguments
    parser = argparse.ArgumentParser(
        description="Run TRIR analysis with YAML configuration"
    )
    parser.add_argument(
        "config",
        nargs="?",
        default="config/trir_analysis_config.yaml",
        help="Path to YAML configuration file",
    )

    args = parser.parse_args()
    config_path = Path(args.config)

    print("=== TRIR Analysis with YAML Configuration ===")
    print(f"Configuration file: {config_path}")

    # Load configuration from YAML
    try:
        config = AnalysisConfig.from_yaml(str(config_path))
        print("✓ Configuration loaded successfully!")
    except FileNotFoundError:
        print(f"✗ Error: Configuration file not found: {config_path}")
        print("Please check the file path and try again.")
        return 1
    except Exception as e:
        print(f"✗ Error loading configuration: {e}")
        return 1


    # Choose which configuration to run
    active_config = config  # Change this to config2 or config3 as needed

    # =========================
    # RUN ANALYSIS
    # =========================

    print("🚀 Starting kinetic analysis")
    print(f"📁 Output folder: {active_config.output_folder}")
    print(f"🔬 Kinetic peaks: {active_config.kinetic_peaks}")

    analyzer = KineticAnalyzer(active_config)
    success = analyzer.run_analysis()

    if success:
        print("\n✅ Analysis completed successfully!")
        print(f"📂 Results saved in: {active_config.output_folder}")
        print(
            f"📊 CSV data saved in: {os.path.join(active_config.output_folder, 'csv_data')}"
        )
    else:
        print("\n❌ Analysis failed!")

    return success


if __name__ == "__main__":
    # Run single analysis
    main()

    # Uncomment to run multiple analyses
    # run_multiple_analyses()
