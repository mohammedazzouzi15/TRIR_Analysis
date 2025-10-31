from trir_analysis.fit_results_plotting import (
    plot_fit_results,
    plot_parameter_correlations,
    read_fit_results,
    plot_rate_distribution,
)
import argparse


def main(file_path):
    data = read_fit_results(file_path)
    # data=data[20000:]
    print("Data columns:", data.columns.tolist())
    print("Data shape:", data.shape)
    print("First few rows:")
    data.sort_values(by=" chi_squared", inplace=True)
    print(data.head())

    plot_rate_distribution(data, min(data[" chi_squared"]) * 1.05)
    # Plot parameter distributions with log scaling
    plot_fit_results(
        data,
        y=" chi_squared",
        xscales=[(100, 10000), (1, 100), (1, 200), (100, 10000)],
        xlabel=[
            "S1->GS time constant (ps)",
            "S1->P time constant (ps)",
            "P->S1 time constant (ps)",
            "P->GS time constant (ps)",
        ],
        chi_thresholds=[min(data[" chi_squared"]) * 1.05, 20],
    )

    # Plot parameter correlations for good fits
    #
    correlation_matrix = plot_parameter_correlations(
        data,
        chi_threshold=min(data[" chi_squared"]) * 1.05,
        xlabel=[
            "S1->GS",
            "S1->P",
            "P->S1",
            "P->GS",
        ],
    )

    print("\nCorrelation matrix for χ² < {}:".format(min(data[" chi_squared"]) * 1.05))
    print(correlation_matrix)


if __name__ == "__main__":
    # Example usage
    parser = argparse.ArgumentParser(description="Plot fit results from TRIR analysis.")
    parser.add_argument(
        "--file", default="fit_results.txt", help="Path to the fit results file."
    )
    args = parser.parse_args()
    main(args.file)
