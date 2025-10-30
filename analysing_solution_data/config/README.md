# YAML Configuration for TRIR Analysis

This directory contains YAML configuration files for the TRIR Analysis package, providing a clean and organized way to manage analysis parameters.

## Files

- `trir_analysis_config.yaml`: Main configuration template with all available parameters
- `../example_yaml_config.py`: Example script showing how to use YAML configurations

## Usage

### Loading Configuration from YAML

```python
from trir_analysis.AnalysisConfig import AnalysisConfig

# Load configuration from YAML file
config = AnalysisConfig.from_yaml("config/trir_analysis_config.yaml")

# Use the configuration for analysis
# ... your analysis code here ...
```

### Saving Configuration to YAML

```python
# Modify configuration programmatically
config.fit_kinetics = True
config.max_iterations = 2000

# Save to YAML file
config.to_yaml("my_custom_config.yaml")
```

## Configuration Sections

### File Paths
- `data_filepath`: Path to your TRIR data file (.csv or .xlsx)
- `output_folder`: Directory for analysis results

### Data Filtering  
- `time_range`: Time window for analysis [min, max] in ps
- `wavelength_range`: Wavelength window [min, max] in cm⁻¹

### Kinetic Analysis
- `peaks`: List of wavelengths for kinetic trace analysis
- `ranges`: Integration ranges around each peak (±cm⁻¹)
- `selected_times`: Time points for spectral plots

### Model Parameters
- `test_mode`: Enable/disable test mode
- `skip_plots`: Skip plot generation 
- `fit_kinetics`: Fit rate constants vs. use fixed values

### Fitting Parameters
- `method`: Optimization algorithm
- `max_iterations`: Maximum fitting iterations
- `rate_bounds`: Bounds for rate constants [min, max]
- `amplitude_bounds`: Bounds for spectral amplitudes

### Rate Constants
- `fixed_rates`: Fixed rate values (when fit_kinetics=false)
- `test_rates`: Values for test mode

## Example Workflow

1. Copy `trir_analysis_config.yaml` to your project directory
2. Modify the parameters for your specific analysis
3. Load the configuration in your analysis script:

```python
# Load your custom configuration
config = AnalysisConfig.from_yaml("my_analysis_config.yaml")

# Run analysis with configuration
from trir_analysis.core import TRIRData, ThreeStateKineticModel

# ... analysis code using config ...
```

## Benefits of YAML Configuration

- **Reproducibility**: Save exact analysis parameters
- **Version Control**: Track parameter changes over time  
- **Collaboration**: Share configurations with colleagues
- **Documentation**: Self-documenting parameter files
- **Flexibility**: Easy to modify without changing code

## Parameter Validation

The configuration system automatically:
- Validates parameter types and ranges
- Sets sensible defaults for missing parameters
- Provides helpful error messages for invalid configurations

For more examples, see `example_yaml_config.py` in the root directory.