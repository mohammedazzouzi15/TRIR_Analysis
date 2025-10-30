<!-- Use this file to provide workspace-specific custom instructions to Copilot. For more details, visit https://code.visualstudio.com/docs/copilot/copilot-customization#_use-a-githubcopilotinstructionsmd-file -->

# TRIR Analysis Package

This package is designed for analyzing transient IR (TRIR) spectra of polymers and small molecules. The package focuses on time-resolved infrared spectroscopy data processing, analysis, and visualization.

## Project Context
- **Domain**: Time-resolved infrared spectroscopy
- **Target**: Polymers and small molecules
- **Main Functions**: Data processing, spectral analysis, fitting algorithms, visualization

## Coding Guidelines
- Use scientific Python stack (numpy, scipy, matplotlib, pandas)
- Follow PEP 8 style guidelines
- Include comprehensive docstrings for spectroscopy functions
- Use type hints for better code clarity
- Implement proper error handling for spectroscopic data
- Include unit tests for analysis functions

## Spectroscopy-Specific Instructions
- Time delays should be handled in picoseconds or femtoseconds
- Wavenumber units should be in cm⁻¹
- Absorbance changes (ΔA) should be the primary data format
- Include proper baseline correction methods
- Implement kinetic fitting for time-resolved data
- Support common file formats (FTIR, spectrometer outputs)