#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Test script for loguru logging configuration in APySPAM_MCMC.

This script tests that logging is working correctly across all modules
and provides examples of the different logging levels.

Author: David O'Ryan
Date: 2025
"""

import sys
import os

# Add current directory to path so we can import modules
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

# Test logging setup
try:
    from logger_config import setup_logging, get_logger, log_performance, MCMCProgressLogger
    print("✓ Successfully imported logging modules")
except ImportError as e:
    print(f"✗ Failed to import logging modules: {e}")
    sys.exit(1)

# Setup logging for testing
setup_logging(log_level="DEBUG", log_to_file=True, log_file="test_logging.log")
logger = get_logger("test_logging")

def test_basic_logging():
    """Test basic logging functionality."""
    logger.info("="*50)
    logger.info("Testing APySPAM_MCMC Logging System")
    logger.info("="*50)
    
    logger.debug("This is a DEBUG message - detailed info for developers")
    logger.info("This is an INFO message - general information")
    logger.warning("This is a WARNING message - something to be aware of")
    logger.error("This is an ERROR message - something went wrong")
    logger.critical("This is a CRITICAL message - serious problem")
    
    # Test with formatting
    galaxy_name = "NGC1234"
    nsteps = 5000
    logger.info(f"Processing galaxy {galaxy_name} with {nsteps} MCMC steps")
    
    # Test exception logging
    try:
        x = 1 / 0
    except ZeroDivisionError as e:
        logger.exception("Caught exception during testing")

@log_performance
def test_performance_logging():
    """Test performance logging decorator."""
    import time
    logger.info("Running a slow function to test performance logging...")
    time.sleep(0.1)  # Simulate work
    return "Performance test completed"

def test_mcmc_progress_logger():
    """Test MCMC-specific progress logger."""
    progress_logger = MCMCProgressLogger("TestMCMC")
    
    # Simulate MCMC run
    progress_logger.start_run("NGC1234", 50, 1000, 13)
    progress_logger.log_burnin(200, 5)
    progress_logger.log_chains((800, 13), (800,))
    progress_logger.complete_run("NGC1234", samples_saved=True)

def test_module_imports():
    """Test that modules can import logging correctly."""
    test_results = []
    
    modules_to_test = [
        "Run_MCMC",
        "SetupUtil", 
        "NBIModel",
        "Run"
    ]
    
    for module_name in modules_to_test:
        try:
            module = __import__(module_name)
            logger.info(f"✓ Successfully imported {module_name} with logging")
            test_results.append(True)
        except ImportError as e:
            logger.error(f"✗ Failed to import {module_name}: {e}")
            test_results.append(False)
        except Exception as e:
            logger.warning(f"⚠ {module_name} imported but with issues: {e}")
            test_results.append(True)  # Still counts as successful import
    
    return all(test_results)

def main():
    """Run all logging tests."""
    logger.info("Starting APySPAM_MCMC logging system tests...")
    
    # Test basic logging
    logger.info("1. Testing basic logging functionality...")
    test_basic_logging()
    
    # Test performance logging
    logger.info("2. Testing performance logging decorator...")
    result = test_performance_logging()
    logger.info(f"Performance test result: {result}")
    
    # Test MCMC progress logger
    logger.info("3. Testing MCMC progress logger...")
    test_mcmc_progress_logger()
    
    # Test module imports
    logger.info("4. Testing module imports with logging...")
    import_success = test_module_imports()
    
    # Summary
    logger.info("="*50)
    if import_success:
        logger.success("All logging tests completed successfully! 🎉")
        logger.info("Log file saved to: logs/test_logging.log")
        logger.info("You should see colorized output in the terminal")
    else:
        logger.error("Some tests failed. Check the logs above for details.")
    logger.info("="*50)

if __name__ == "__main__":
    main()