# TRIR Analysis Package

A Python package for analyzing transient infrared (TRIR) spectra of polymers and small molecules, with specialized support for kinetic modeling and parameter sampling.

## Overview

This package provides tools for processing, analyzing, and visualizing time-resolved infrared spectroscopy data. It includes modules for data import, kinetic fitting with three-state models, parameter sampling, and comprehensive visualization specifically designed for polymer and small molecule systems.

## Features

- **Data Import**: Read CSV files with time delays as rows and wavenumbers as columns
- **Three-State Kinetic Model**: Ground State ⇌ Exciton → Polaron kinetic modeling
- **Parameter Sampling**: Comprehensive sampling of rate constants within user-defined bounds
- **Kinetic Fitting**: Multi-exponential decay fitting and global fitting algorithms
- **Visualization**: Publication-ready plots including kinetic traces, spectral evolution, and heatmaps
- **Analysis Tools**: Peak analysis, baseline correction, and statistical analysis

## Installation

```bash
pip install -e .
```

## Quick Start

```python
import trir_analysis as trir

# Load TRIR data from CSV
data = trir.load_csv('your_data.csv')

# Set up analysis configuration
config = trir.AnalysisConfig(
    data_filepath='your_data.csv',
    time_range=(0, 3000),  # ps
    wavelength_range=(1250, 1650),  # cm⁻¹
    kinetic_peaks=[1260, 1360, 1394],  # cm⁻¹
    rate_bounds={
        "k_1": (1/10000, 1/100),  # ps⁻¹
        "k2": (1/10, 1),
        "k3": (1/2, 10),
        "k_2": (1/10000, 1/100)
    }
)

# Run parameter sampling
results = trir.run_parameter_sampling(config)

# Generate kinetic model and fit
model = trir.ThreeStateKineticModel(
    wavelengths=data.wavenumbers,
    time_delays=data.time_delays
)

# Fit the model
fit_result = model.fit_global(data, config)

# Create visualizations
trir.plot_kinetic_traces(data, config.kinetic_peaks)
trir.plot_spectral_evolution(data)
```

## Project Structure

```
trir_analysis/
├── core/           # Core data structures and kinetic models
├── io/             # Data input/output for CSV and other formats
├── analysis/       # Kinetic fitting and parameter sampling
├── visualization/  # Plotting and figure generation
└── utils/          # Utility functions and constants
```

## Key Components

### Three-State Kinetic Model
- Ground State (GS): Initial bleached state
- Exciton (EX): Exciton state formed upon photoexcitation  
- Polaron (P): Charge-separated state

### Rate Equations
```
GS ←(k_1)— EX —(k2)→ P
    ←(k_2)————————┘
```

### Parameter Sampling
- Grid-based sampling of rate constant combinations
- Chi-squared analysis for model quality assessment
- Statistical analysis of parameter correlations

## Requirements

- Python 3.8+
- NumPy
- SciPy  
- Matplotlib
- Pandas
- Scikit-learn
- LMfit

## License

MIT License

## Contributing

Contributions are welcome! Please feel free to submit a Pull Request.