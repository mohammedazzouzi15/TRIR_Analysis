# TRIR Experimental Data Analysis

This directory contains scripts for analyzing time-resolved infrared (TRIR) spectroscopy data.

## Prerequisites

Ensure you have activated the TRIR_analysis conda environment:
```bash
conda activate TRIR_analysis
```

## Analysis Workflow

Follow these steps in order to perform a complete TRIR analysis:

### 1. Plot Transient IR Spectra
Generate overview plots and visualize the raw experimental data:
```bash
python plot_transient_ir.py
```
This creates:
- Comprehensive 4-panel overview plots
- Specific analysis plots (early time dynamics, bleach/absorption regions)
- Saved figures in `transient_ir_figures/`
- CSV exports of plotted data
- Log file: `transient_ir_figures/log_file.txt`

**Configuration**: Edit `config/Generate_fit_plots.yaml` to customize:
- Time range to analyze
- Wavelength range
- Kinetic peaks to trace
- Selected time delays for spectra

### 2. Run Kinetic Sampling
Perform Bayesian sampling to fit kinetic models and explore parameter space:
```bash
python run_kinetic_analysis.py config/Run_sampling.yaml
```
This performs:
- MCMC sampling of kinetic parameters
- Model fitting to selected wavelength ranges
- Generation of posterior distributions
- Output saved to `sampling_output/`

### 3. Analyze Single Rate Constant Set
Analyze the data using a specific set of rate constants:
```bash
python run_kinetic_analysis.py config/Generate_fit_plots.yaml
```
This generates:
- Detailed fit results for specific kinetic parameters
- CSV exports in `analysis_results/csv_data/`
- Model comparison and summary statistics

### 4. Plot Fit Results
Create publication-quality plots of the sampling and fitting results:
```bash
python plot_fit_results.py
```
This creates:
- Visualization of posterior distributions
- Fitted kinetic traces vs experimental data
- Parameter correlation plots
- Saved figures and summary reports

## Configuration Files

All analysis parameters are controlled via YAML configuration files in `config/`:

- `Generate_fit_plots.yaml` - Controls plotting and single-fit analysis
- `Run_sampling.yaml` - Controls Bayesian sampling parameters

See `config/README.md` for detailed configuration options.

## Input Data

Place your experimental TRIR data in `experimental_data/`:
- CSV format with time delays (ps) and wavenumbers (cm⁻¹)
- Background-subtracted spectra recommended
- Example: `IDTBT_HMW_film_bckg_sub.csv`

## Output Structure

- `transient_ir_figures/` - Plots and raw data visualizations
- `sampling_output/` - MCMC sampling results
- `analysis_results/` - Fitted parameters and model comparisons

## Troubleshooting

- **Import errors**: Ensure the conda environment is activated
- **File not found**: Check that data file paths in config YAML files are correct
- **Logging issues**: Log files are saved to `transient_ir_figures/log_file.txt`