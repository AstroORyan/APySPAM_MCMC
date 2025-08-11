# -*- coding: utf-8 -*-
"""
Likelihood Calculator Module

This module contains the likelihood calculation functions for comparing
simulated galaxy images with observations using chi-squared statistics.

Author: David O'Ryan (refactored)  
Date: 2025
"""
import numpy as np
import uuid
import matplotlib.pyplot as plt
from Run import Run
from mcmc_utilities import PriorChecks


class LikelihoodCalculator:
    """
    Class for calculating likelihood of MCMC parameters given observed data.
    """
    
    @staticmethod
    def calculate_likelihood(theta, input_image, sigma_image, proj, resolution, 
                           filters, spectral_density_1, spectral_density_2, z):
        """
        Calculate log-likelihood for given parameters.
        
        Parameters:
        -----------
        theta : np.array
            MCMC parameter vector
        input_image : np.array
            Observed galaxy image
        sigma_image : np.array
            Uncertainty image
        proj : np.array
            Projection parameters
        resolution : float
            Image resolution
        filters : list
            Filter transmission curves
        spectral_density_1, spectral_density_2 : np.array
            Stellar population spectra
        z : float
            Redshift
            
        Returns:
        --------
        float : Log-likelihood value
        """
        # Check priors
        ln_prior, corrected_theta = PriorChecks.validate_parameters(
            theta, [input_image.shape[0], input_image.shape[1]]
        )
        
        # If priors are not satisfied, return early
        if ln_prior == -np.inf:
            return -np.inf
            
        # Run simulation
        candidate_sim_image, no_int_flag = Run.main(
            corrected_theta,
            proj,
            resolution,
            filters,
            [input_image.shape[0], input_image.shape[1]],
            spectral_density_1,
            spectral_density_2,
            z,
        )
        
        # Calculate chi-squared statistics
        chi_squared_total, chi_squared_active = LikelihoodCalculator._calculate_chi_squared(
            input_image, candidate_sim_image, sigma_image
        )
        
        # Handle simulation flags
        if no_int_flag:
            ln_prior = -np.inf
            
        # Check for valid simulation
        mask = candidate_sim_image > 0
        if np.sum(mask) == 0.0:
            ln_prior = -np.inf
            chi_squared_active = -np.inf
            
        # Calculate final likelihood
        ln_like = -(chi_squared_total / 2 + chi_squared_active / 2) + ln_prior + 1
        
        # Handle NaN values
        if np.isnan(ln_like):
            ln_like = -np.inf
            
        return ln_like
    
    @staticmethod
    def _calculate_chi_squared(observed_image, simulated_image, sigma_image):
        """
        Calculate chi-squared statistics for image comparison.
        
        Parameters:
        -----------
        observed_image : np.array
            Observed galaxy image
        simulated_image : np.array
            Simulated galaxy image
        sigma_image : np.array
            Uncertainty image
            
        Returns:
        --------
        tuple : (total_chi_squared, active_chi_squared)
            Total and active region chi-squared values
        """
        N = observed_image.shape[0] * observed_image.shape[1]
        
        # Total chi-squared
        sigma_array = (observed_image - simulated_image) ** 2 / (2 * (sigma_image ** 2))
        total_chi_squared = (1 / N) * np.sum(sigma_array)
        
        # Active region chi-squared (where simulation has flux)
        mask = simulated_image > 0
        if np.sum(mask) > 0:
            active_sig_arr = ((observed_image[mask] - simulated_image[mask]) ** 2) / (
                2 * (sigma_image[mask] ** 2)
            )
            active_chi_squared = (1 / np.sum(mask)) * np.sum(active_sig_arr)
        else:
            active_chi_squared = -np.inf
            
        return total_chi_squared, active_chi_squared
    
    @staticmethod
    def save_diagnostic_image(candidate_image, ln_like, save_path=None):
        """
        Save diagnostic image for high-likelihood models.
        
        Parameters:
        -----------
        candidate_image : np.array
            Simulated galaxy image
        ln_like : float
            Log-likelihood value
        save_path : str, optional
            Path to save directory
        """
        if ln_like >= -2.0:
            output_name = str(uuid.uuid4())
            plt.figure()
            plt.imshow(-2.5 * np.log10(candidate_image) - 48.6)
            plt.title(f'Sim. Ln_like = {ln_like:.3f}')
            
            if save_path:
                filename = f'{save_path}/diagnostic_{output_name}.png'
            else:
                filename = f'diagnostic_{output_name}.png'
                
            plt.savefig(filename)
            plt.close()