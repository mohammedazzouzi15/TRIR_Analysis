"""
Logging utilities for TRIR Analysis package.

This module provides a centralized logging system that saves all output to log files
in the sampling_output directory while still displaying messages to the console.
"""

import logging
import sys
from datetime import datetime
from pathlib import Path
from typing import Optional


class TRIRLogger:
    """
    A logger class specifically designed for TRIR analysis.
    
    This logger saves all output to a log file in the sampling_output directory
    while also displaying messages to the console.
    """
    
    def __init__(self, name: str = "trir_analysis", log_dir: Optional[str] = None):
        """
        Initialize the TRIR logger.
        
        Parameters:
        -----------
        name : str
            Name of the logger
        log_dir : str, optional
            Directory to save log files. If None, uses sampling_output in the current directory.
        """
        self.name = name
        
        # Determine log directory
        if log_dir is None:
            # Try to find sampling_output directory
            current_dir = Path.cwd()
            sampling_output = current_dir / "sampling_output"
            
            # If we're in a subdirectory, look for sampling_output in parent directories
            if not sampling_output.exists():
                for parent in current_dir.parents:
                    potential_path = parent / "sampling_output"
                    if potential_path.exists():
                        sampling_output = potential_path
                        break
                    # Also check analysing_film_data/sampling_output
                    potential_path = parent / "analysing_film_data" / "sampling_output"
                    if potential_path.exists():
                        sampling_output = potential_path
                        break
            
            # Create sampling_output if it doesn't exist
            sampling_output.mkdir(exist_ok=True)
            self.log_dir = sampling_output
        else:
            self.log_dir = Path(log_dir)
            self.log_dir.mkdir(parents=True, exist_ok=True)
        
        # Create logger
        self.logger = logging.getLogger(name)
        self.logger.setLevel(logging.INFO)
        
        # Remove any existing handlers to avoid duplicates
        self.logger.handlers.clear()
        
        # Create formatters
        file_formatter = logging.Formatter(
            '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
        )
        console_formatter = logging.Formatter('%(message)s')
        
        # Create file handler with timestamp
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        log_filename = f"trir_analysis_{timestamp}.log"
        log_filepath = self.log_dir / log_filename
        
        file_handler = logging.FileHandler(log_filepath, mode='w', encoding='utf-8')
        file_handler.setLevel(logging.INFO)
        file_handler.setFormatter(file_formatter)
        
        # Create console handler
        console_handler = logging.StreamHandler(sys.stdout)
        console_handler.setLevel(logging.INFO)
        console_handler.setFormatter(console_formatter)
        
        # Add handlers to logger
        self.logger.addHandler(file_handler)
        self.logger.addHandler(console_handler)
        
        self.log_filepath = log_filepath
        
        # Log initialization
        self.info("TRIR Analysis Logger initialized")
        self.info(f"Log file: {self.log_filepath}")
        self.info("=" * 60)
    
    def info(self, message: str):
        """Log an info message."""
        self.logger.info(message)
    
    def warning(self, message: str):
        """Log a warning message."""
        self.logger.warning(message)
    
    def error(self, message: str):
        """Log an error message."""
        self.logger.error(message)
    
    def debug(self, message: str):
        """Log a debug message."""
        self.logger.debug(message)
    
    def log_analysis_start(self, analysis_type: str, config_info: Optional[dict] = None):
        """Log the start of an analysis."""
        self.info(f"Starting {analysis_type}")
        if config_info:
            for key, value in config_info.items():
                self.info(f"  {key}: {value}")
    
    def log_analysis_end(self, analysis_type: str, success: bool = True, results: Optional[dict] = None):
        """Log the end of an analysis."""
        status = "✅ COMPLETED" if success else "❌ FAILED"
        self.info(f"{analysis_type} {status}")
        if results:
            for key, value in results.items():
                self.info(f"  {key}: {value}")
    
    def log_statistics(self, label: str, values, chi_threshold: Optional[float] = None):
        """Log statistical information."""
        if hasattr(values, '__len__') and len(values) > 0:
            import numpy as np
            mean_val = np.mean(values)
            std_val = np.std(values)
            threshold_text = f" (χ² < {chi_threshold})" if chi_threshold else ""
            self.info(f"Statistics for {label}{threshold_text}:")
            self.info(f"  Mean: {mean_val}")
            self.info(f"  Std:  {std_val}")
            self.info(f"  Count: {len(values)}")
        else:
            self.warning(f"No data available for statistics: {label}")
    
    def log_fit_results(self, fit_results: dict):
        """Log fit results in a structured format."""
        self.info("Fit Results:")
        self.info("-" * 40)
        for key, value in fit_results.items():
            if isinstance(value, float):
                if key.startswith('k'):
                    # Rate constants - show as rates and lifetimes
                    if value > 0:
                        lifetime = 1/value
                        self.info(f"  {key}: {value:.2e} ps⁻¹ (τ = {lifetime:.1f} ps)")
                    else:
                        self.info(f"  {key}: {value:.2e} ps⁻¹")
                elif 'chi' in key.lower():
                    self.info(f"  {key}: {value:.2e}")
                else:
                    self.info(f"  {key}: {value:.3f}")
            else:
                self.info(f"  {key}: {value}")
    
    def get_log_filepath(self) -> str:
        """Get the path to the current log file."""
        return str(self.log_filepath)


# Global logger instance
_global_logger = None


def get_logger(name: str = "trir_analysis", log_dir: Optional[str] = None) -> TRIRLogger:
    """
    Get or create a global TRIR logger instance.
    
    Parameters:
    -----------
    name : str
        Name of the logger
    log_dir : str, optional
        Directory to save log files
        
    Returns:
    --------
    TRIRLogger
        The logger instance
    """
    global _global_logger
    if _global_logger is None:
        _global_logger = TRIRLogger(name, log_dir)
    return _global_logger


def log_print(*args, **kwargs):
    """
    A replacement for print() that logs to both console and file.
    
    This function can be used as a drop-in replacement for print statements.
    """
    # Convert args to string like print does
    message = ' '.join(str(arg) for arg in args)
    
    # Get the logger
    logger = get_logger()
    
    # Log the message
    logger.info(message)


# Convenience function to replace print statements
def setup_logging_for_module(log_dir: Optional[str] = None) -> TRIRLogger:
    """
    Set up logging for a module and return the logger.
    
    This function can be called at the beginning of any module to set up logging.
    """
    return get_logger(log_dir=log_dir)