"""
Simple logging setup for TRIR Analysis scripts.

This script provides a simple way to set up logging that saves all print statements
to a log file in the sampling_output directory.
"""

import sys
import logging
from datetime import datetime
from pathlib import Path


def setup_script_logging(script_name="trir_script", sampling_output_dir=None):
    """
    Set up logging for a script that saves to sampling_output directory.
    
    Parameters:
    -----------
    script_name : str
        Name of the script (used in log filename)
    sampling_output_dir : str, optional
        Path to sampling_output directory. If None, tries to find it automatically.
        
    Returns:
    --------
    logging.Logger
        Configured logger instance
    """
    # Find sampling_output directory
    if sampling_output_dir is None:
        current_dir = Path.cwd()
        
        # Look for sampling_output in current directory
        sampling_output = current_dir / "sampling_output"
        
        # If not found, look in parent directories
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
        
        # Create if it doesn't exist
        sampling_output.mkdir(exist_ok=True)
    else:
        sampling_output = Path(sampling_output_dir)
        sampling_output.mkdir(parents=True, exist_ok=True)
    
    # Create logger
    logger = logging.getLogger(script_name)
    logger.setLevel(logging.INFO)
    
    # Clear any existing handlers
    logger.handlers.clear()
    
    # Create formatters
    file_formatter = logging.Formatter(
        '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    console_formatter = logging.Formatter('%(message)s')
    
    # Create file handler
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_filename = f"{script_name}_{timestamp}.log"
    log_filepath = sampling_output / log_filename
    
    file_handler = logging.FileHandler(log_filepath, mode='w', encoding='utf-8')
    file_handler.setLevel(logging.INFO)
    file_handler.setFormatter(file_formatter)
    
    # Create console handler
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(logging.INFO)
    console_handler.setFormatter(console_formatter)
    
    # Add handlers
    logger.addHandler(file_handler)
    logger.addHandler(console_handler)
    
    # Log initialization
    logger.info("=" * 60)
    logger.info(f"TRIR Analysis - {script_name}")
    logger.info(f"Log file: {log_filepath}")
    logger.info("=" * 60)
    
    return logger


def log_statistics(logger, label, values, chi_threshold=None):
    """
    Log statistical information using the provided logger.
    
    Parameters:
    -----------
    logger : logging.Logger
        Logger instance
    label : str
        Description of the data
    values : array-like
        Values to compute statistics for
    chi_threshold : float, optional
        Chi-squared threshold used for filtering
    """
    if hasattr(values, '__len__') and len(values) > 0:
        import numpy as np
        mean_val = np.mean(values)
        std_val = np.std(values)
        threshold_text = f" (χ² < {chi_threshold})" if chi_threshold else ""
        logger.info(f"Statistics for {label}{threshold_text}:")
        logger.info(f"  Mean: {mean_val}")
        logger.info(f"  Std:  {std_val}")
        logger.info(f"  Count: {len(values)}")
    else:
        logger.warning(f"No data available for statistics: {label}")


def log_fit_results(logger, fit_results):
    """
    Log fit results in a structured format.
    
    Parameters:
    -----------
    logger : logging.Logger
        Logger instance
    fit_results : dict
        Dictionary containing fit results
    """
    logger.info("Fit Results:")
    logger.info("-" * 40)
    for key, value in fit_results.items():
        if isinstance(value, float):
            if key.startswith('k'):
                # Rate constants - show as rates and lifetimes
                if value > 0:
                    lifetime = 1/value
                    logger.info(f"  {key}: {value:.2e} ps⁻¹ (τ = {lifetime:.1f} ps)")
                else:
                    logger.info(f"  {key}: {value:.2e} ps⁻¹")
            elif 'chi' in key.lower():
                logger.info(f"  {key}: {value:.2e}")
            else:
                logger.info(f"  {key}: {value:.3f}")
        else:
            logger.info(f"  {key}: {value}")


class LoggingPrint:
    """A class that can replace print statements to log to both console and file."""
    
    def __init__(self, logger):
        self.logger = logger
    
    def __call__(self, *args, **kwargs):
        """Make the class callable like print()."""
        # Convert args to string like print does
        message = ' '.join(str(arg) for arg in args)
        self.logger.info(message)


def setup_print_logging(script_name="trir_script", sampling_output_dir=None):
    """
    Set up logging and return a print-like function that logs to file.
    
    Returns:
    --------
    tuple
        (logger, log_print) where log_print can be used as a replacement for print
    """
    logger = setup_script_logging(script_name, sampling_output_dir)
    log_print = LoggingPrint(logger)
    return logger, log_print