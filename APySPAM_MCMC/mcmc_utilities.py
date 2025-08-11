# -*- coding: utf-8 -*-
"""
MCMC Utilities Module

This module contains utility functions for MCMC analysis including
image processing, statistical calculations, and data I/O functions.

Author: David O'Ryan (refactored)
Date: 2025
"""
import glob
import numpy as np
import os
import uuid
from astropy.stats import sigma_clip


class MCMCUtilities:
    """
    Utility functions for MCMC galaxy fitting analysis.
    """
    
    @staticmethod
    def sigma_calc(input_image):
        """
        Calculate sigma image for chi-squared analysis.
        
        Parameters:
        -----------
        input_image : np.array
            Input galaxy image
            
        Returns:
        --------
        np.array : Sigma image for uncertainty estimation
        """
        # Artificial Cleaning of Input
        image_clean = input_image.copy()
        image_clean[image_clean <= 0] = np.min(np.abs(image_clean))
        factor = 1e-28
        image_clean = image_clean / factor
        sigma_image = np.sqrt(image_clean)
        sigma_image[sigma_image == 0] = np.min(sigma_image[sigma_image > 0])
        sigma_image_exp = (sigma_image * factor).astype("float64")
        
        return sigma_image_exp
    
    @staticmethod
    def star_remove(image):
        """
        Remove stellar contamination using sigma clipping.
        
        Parameters:
        -----------
        image : np.array
            Input galaxy image
            
        Returns:
        --------
        np.array : Image with stars removed
        """
        clipped_image = sigma_clip(image, sigma=10, maxiters=1, cenfunc="median")
        mask = clipped_image.mask
        
        stellar_pixels = np.where(mask)
        
        for i in range(len(stellar_pixels[0])):
            x = stellar_pixels[0][i]
            y = stellar_pixels[1][i]
            
            # Boundary checking
            x = max(3, min(x, image.shape[0] - 4))
            y = max(3, min(y, image.shape[1] - 4))
            
            replacement = (np.median(image[x - 3 : x + 3, y - 3 : y + 3]) * 
                         np.random.random([6, 6]))
            
            image[x - 3 : x + 3, y - 3 : y + 3] = replacement
        
        return image
    
    @staticmethod
    def binary_creator(image):
        """
        Create binary mask for galaxy detection.
        
        Parameters:
        -----------
        image : np.array
            Input galaxy image
            
        Returns:
        --------
        np.array : Binary mask for galaxy regions
        """
        input_image_mags = -2.5 * np.log10(image) - 48.6
        input_image_mags[np.isnan(input_image_mags)] = 30
        
        cutoff_max = 16
        cutoff_min = 21
        
        binary_image = input_image_mags.copy()
        binary_image[binary_image < cutoff_max] = 0
        binary_image[binary_image > cutoff_min] = 0
        binary_image[binary_image > 0] = 1
        
        return binary_image
    
    @staticmethod
    def observation_import(path, redshifts):
        """
        Import observation data and metadata.
        
        Parameters:
        -----------
        path : str
            Path to observation file
        redshifts : pd.DataFrame
            DataFrame containing redshift and metadata
            
        Returns:
        --------
        tuple : (image, redshift, block_reduce, galaxy_name)
        """
        input_image = np.load(path)
        galaxy_name = os.path.splitext(os.path.basename(path))[0]
        
        temp_z = redshifts.query("Names == @galaxy_name")["Redshift"].iloc[0]
        block_reduce = redshifts.query("Names == @galaxy_name")["block_reduce"].iloc[0]
        
        return input_image, temp_z, block_reduce, galaxy_name
    
    @staticmethod
    def safe_save_results(samples, galaxy_name, base_path):
        """
        Safely save MCMC results with fallback naming.
        
        Parameters:
        -----------
        samples : np.array
            MCMC samples to save
        galaxy_name : str
            Galaxy identifier
        base_path : str
            Base directory for saving
            
        Returns:
        --------
        str : Actual filename used for saving
        """
        try:
            filename = os.path.join(base_path, f"Run_Samples_{galaxy_name}.npy")
            np.save(filename, samples)
            return filename
        except (IOError, OSError):
            output_name = str(uuid.uuid4())
            filename = os.path.join(base_path, f"Run_Samples_{output_name}.npy")
            print(f"WARNING! Savename didn't work. Have saved current run as {output_name}")
            np.save(filename, samples)
            return filename


class PriorChecks:
    """
    Functions for checking MCMC parameter priors.
    """
    
    @staticmethod
    def validate_parameters(theta, dims=None):
        """
        Validate MCMC parameters against physical constraints.
        
        Parameters:
        -----------
        theta : np.array
            MCMC parameter vector [z, vx, vy, vz, m1, m2, r1, r2, p1, p2, t1, t2, t]
        dims : list, optional
            Image dimensions [not currently used]
            
        Returns:
        --------
        tuple : (log_prior, corrected_theta)
            Log prior probability and corrected parameter vector
        """
        z = theta[0]
        v = theta[1:4]
        m1, m2, r1, r2, p1, p2, t1, t2, t = theta[4:]
        phis = np.asarray([p1, p2])
        thetas = np.asarray([t1, t2])
        
        # Physical constraints
        if any(np.asarray([m1, m2, r1, r2]) < 0.0):
            return -np.inf, theta
            
        if not (-10 <= z <= 10):
            return -np.inf, theta
            
        if not all(-10 <= v_i <= 10 for v_i in v):
            return -np.inf, theta
            
        if np.linalg.norm(v) == 0.0:
            return -7e6, theta
            
        # Mass constraints (in units of 10^11 solar masses)
        if not all(0.01 <= m <= 10 for m in [m1, m2]):
            return -np.inf, theta
            
        # Radius constraints (in units of disk scale lengths)
        if not all(0.01 <= r <= 4 for r in [r1, r2]):
            return -np.inf, theta
            
        # Angular constraints
        if (any(phis > 180) or any(phis < 0.0) or 
            any(thetas < 0.0) or any(thetas > 180)):
            return -np.inf, theta
            
        # Mass ratio constraints
        if (int(1000 * (m1 / (m1 + m2))) == 0 or 
            int(1000 * (m2 / (m1 + m2))) == 0):
            return -np.inf, theta
            
        # Surface density constraints
        if m1 / r1 > 5 or m2 / r2 > 5:
            return -np.inf, theta
        if m1 / r1 < 0.5 or m2 / r2 < 0.5:
            return -np.inf, theta
            
        # Time constraint
        if not (-7 <= t <= -3):
            return -np.inf, theta
        
        # Parameter corrections
        m1, m2, r1, r2 = abs(m1), abs(m2), abs(r1), abs(r2)
        p1, p2, t1, t2 = abs(p1), abs(p2), abs(t1), abs(t2)
        
        if t > 0:
            t = -t
        if t < -3:
            t = -5
        if t > -7:
            t = -5
            
        corrected_theta = np.array([z, v[0], v[1], v[2], m1, m2, r1, r2, p1, p2, t1, t2, t])
        
        return 0, corrected_theta