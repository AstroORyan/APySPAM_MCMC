# -*- coding: utf-8 -*-
"""
Galaxy Components Module

This module contains functions for calculating halo, disk, and bulge 
mass distributions for N-body galaxy simulations.

Author: David O'Ryan (refactored)
Date: 2025
"""
import math
import numpy as np


class GalaxyComponents:
    """
    Class containing static methods for galaxy component calculations.
    """
    
    @staticmethod
    def calculate_halo_distribution(nmax, alphahalo, qhalo, rchalo, mhalo, pi, rad, dr):
        """
        Calculate halo mass and density distribution.
        
        Parameters:
        -----------
        nmax : int
            Maximum number of radial points
        alphahalo : float
            Halo normalization constant
        qhalo : float
            Halo parameter
        rchalo : float
            Characteristic halo radius
        mhalo : float
            Halo mass
        pi : float
            Pi constant
        rad : np.array
            Radius array
        dr : float
            Radius step
            
        Returns:
        --------
        tuple : (rho_halo, mass_halo)
            Halo density and mass arrays
        """
        # vectorized halo calculation
        r_vals = rad[:nmax]
        x_vals = r_vals / rchalo
        
        # calculate the local rho based (vectorized)
        sqrtpi = math.sqrt(pi)
        rho_tmp_vals = (
            alphahalo
            / (2 * sqrtpi * sqrtpi * sqrtpi)
            * (np.exp(-x_vals * x_vals) / (x_vals * x_vals + qhalo * qhalo))
        )
        
        # renormalize for the new halo size
        rho_tmp_vals = rho_tmp_vals / (rchalo * rchalo * rchalo)
        
        # calculate mass in local shell, and update total mass (vectorized)
        dm_vals = rho_tmp_vals * 4 * pi * r_vals * r_vals * dr
        mtot_vals = np.cumsum(dm_vals)
        
        rho_halo = rho_tmp_vals * mhalo
        mass_halo = mtot_vals * mhalo
        
        return rho_halo, mass_halo
    
    @staticmethod
    def calculate_disk_distribution(nmax, hdisk, pi, rad, dr):
        """
        Calculate disk mass and density distribution.
        
        Parameters:
        -----------
        nmax : int
            Maximum number of radial points
        hdisk : float
            Disk scale length
        pi : float
            Pi constant
        rad : np.array
            Radius array
        dr : float
            Radius step
            
        Returns:
        --------
        tuple : (rho_disk, mass_disk)
            Disk density and mass arrays
        """
        rd_vals = rad[:nmax]
        
        # find the local density in the disk (vectorized)
        rho_local_vals = np.exp(-rd_vals / hdisk) / (8 * pi * hdisk * hdisk)
        
        # find the mass in the spherical shell (vectorized)
        mnew_vals = 4 * pi * rho_local_vals * rd_vals * rd_vals * dr
        mass_disk = np.cumsum(mnew_vals)
        
        return rho_local_vals, mass_disk
    
    @staticmethod
    def calculate_bulge_distribution(nmax, hbulge, mbulge, pi, rad, dr):
        """
        Calculate bulge mass and density distribution.
        
        Parameters:
        -----------
        nmax : int
            Maximum number of radial points
        hbulge : float
            Bulge scale length
        mbulge : float
            Bulge mass
        pi : float
            Pi constant
        rad : np.array
            Radius array
        dr : float
            Radius step
            
        Returns:
        --------
        tuple : (rho_bulge, mass_bulge)
            Bulge density and mass arrays
        """
        rd_vals = rad[:nmax]
        
        # find the local density in the bulge (vectorized)
        rho_local_vals = np.exp(-rd_vals * rd_vals / (hbulge * hbulge))
        
        # find the mass in the spherical shell (vectorized)
        mnew_vals = 4 * pi * rho_local_vals * rd_vals * rd_vals * dr
        mass_bulge_raw = np.cumsum(mnew_vals)
        
        # renormalize distribution
        factor = mbulge / mass_bulge_raw[nmax - 1]
        mass_bulge = mass_bulge_raw * factor
        rho_bulge = rho_local_vals * factor
        
        return rho_bulge, mass_bulge
    
    @staticmethod
    def calculate_velocity_dispersion(nmax, radius, masses, density, G):
        """
        Calculate velocity dispersion using vectorized operations where possible.
        
        Parameters:
        -----------
        nmax : int
            Maximum number of radial points
        radius : np.array
            Radius array
        masses : np.array
            Mass array
        density : np.array
            Density array
        G : float
            Gravitational constant
            
        Returns:
        --------
        tuple : (vr, vr2)
            Velocity dispersion arrays
        """
        vr2 = np.zeros(nmax)
        vr = np.zeros(nmax)
        
        # This still requires a loop due to the cumulative nature
        # but we vectorize the inner calculation
        dr_calc = radius[nmax - 1] / nmax
        for j in range(nmax):
            if j < nmax:
                rr_range = radius[j] + dr_calc * np.arange(1, nmax - j + 1)
                m_range = masses[j:nmax]
                rh_range = density[j:nmax]
                
                dp_vals = rh_range * G * m_range / (rr_range * rr_range) * dr_calc
                p = np.sum(dp_vals)
                
                vr2[j] = p / density[j] if density[j] != 0 else 0
                vr[j] = math.sqrt(vr2[j])
        
        return vr, vr2