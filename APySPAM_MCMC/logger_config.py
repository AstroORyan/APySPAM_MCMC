# -*- coding: utf-8 -*-
"""
Logging Configuration for APySPAM_MCMC

This module sets up consistent logging throughout the APySPAM_MCMC codebase
using loguru for better debugging and monitoring.

Author: David O'Ryan
Date: 2025
"""

import sys
import os
from loguru import logger


def setup_logging(log_level="INFO", log_to_file=True, log_file="apyspam_mcmc.log"):
    """
    Configure loguru logging for APySPAM_MCMC.
    
    Parameters:
    -----------
    log_level : str
        Logging level ("DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL")
    log_to_file : bool
        Whether to log to file in addition to terminal
    log_file : str
        Log file name
    """
    # Remove default handler
    logger.remove()
    
    # Add colorized terminal handler with custom format
    logger.add(
        sys.stdout,
        level=log_level,
        format="<green>{time:YYYY-MM-DD HH:mm:ss}</green> | "
               "<level>{level: <8}</level> | "
               "<cyan>{name}</cyan>:<cyan>{function}</cyan>:<cyan>{line}</cyan> | "
               "<level>{message}</level>",
        colorize=True,
        backtrace=True,
        diagnose=True
    )
    
    # Add file handler if requested
    if log_to_file:
        # Create logs directory if it doesn't exist
        log_dir = "logs"
        if not os.path.exists(log_dir):
            os.makedirs(log_dir)
            
        log_path = os.path.join(log_dir, log_file)
        
        logger.add(
            log_path,
            level="DEBUG",  # Always log everything to file
            format="{time:YYYY-MM-DD HH:mm:ss} | {level: <8} | {name}:{function}:{line} | {message}",
            rotation="10 MB",  # Rotate when file reaches 10 MB
            retention="7 days",  # Keep logs for 7 days
            compression="zip",  # Compress rotated logs
            backtrace=True,
            diagnose=True
        )
    
    return logger


def get_logger(name=None):
    """
    Get a logger instance for a specific module.
    
    Parameters:
    -----------
    name : str, optional
        Logger name (usually __name__)
        
    Returns:
    --------
    loguru.Logger
        Configured logger instance
    """
    if name:
        return logger.bind(name=name)
    return logger


# Performance logging decorator
def log_performance(func):
    """
    Decorator to log function execution time.
    Useful for monitoring performance improvements.
    """
    import time
    from functools import wraps
    
    @wraps(func)
    def wrapper(*args, **kwargs):
        start_time = time.perf_counter()
        logger.debug(f"Starting {func.__name__}")
        
        try:
            result = func(*args, **kwargs)
            end_time = time.perf_counter()
            execution_time = end_time - start_time
            
            logger.info(f"{func.__name__} completed in {execution_time:.4f} seconds")
            return result
            
        except Exception as e:
            end_time = time.perf_counter()
            execution_time = end_time - start_time
            
            logger.error(f"{func.__name__} failed after {execution_time:.4f} seconds: {e}")
            raise
    
    return wrapper


# MCMC progress logging
class MCMCProgressLogger:
    """Logger for MCMC progress tracking."""
    
    def __init__(self, logger_name="MCMC"):
        self.logger = get_logger(logger_name)
        self.start_time = None
        
    def start_run(self, galaxy_name, nwalkers, nsteps, ndim):
        """Log the start of an MCMC run."""
        import time
        self.start_time = time.perf_counter()
        
        self.logger.info("="*60)
        self.logger.info(f"Starting MCMC for galaxy: {galaxy_name}")
        self.logger.info(f"Configuration: {nwalkers} walkers, {nsteps} steps, {ndim} dimensions")
        self.logger.info("="*60)
        
    def log_burnin(self, burnin_steps, thin_factor):
        """Log burn-in parameters."""
        self.logger.info(f"Burn-in steps: {burnin_steps}")
        self.logger.info(f"Thinning factor: {thin_factor}")
        
    def log_chains(self, chain_shape, log_prob_shape):
        """Log chain information."""
        self.logger.info(f"Final chain shape: {chain_shape}")
        self.logger.info(f"Log probability shape: {log_prob_shape}")
        
    def complete_run(self, galaxy_name, samples_saved=True):
        """Log completion of MCMC run."""
        if self.start_time:
            import time
            total_time = time.perf_counter() - self.start_time
            self.logger.success(f"MCMC completed for {galaxy_name} in {total_time/60:.2f} minutes")
        
        if samples_saved:
            self.logger.info(f"Samples saved successfully for {galaxy_name}")
        else:
            self.logger.warning(f"Issue saving samples for {galaxy_name}")
            
        self.logger.info("="*60)


# Initialize default logging configuration
# This will be called when the module is imported
setup_logging()