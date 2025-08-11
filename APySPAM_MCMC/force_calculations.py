# -*- coding: utf-8 -*-
"""
Force Calculations Module

This module contains optimized force calculation functions for N-body simulations,
including vectorized particle force calculations and dynamical friction.

Author: David O'Ryan (refactored)
Date: 2025
"""
import math
import numpy as np


class ForceCalculations:
    """
    Class containing static methods for force calculations.
    """
    
    @staticmethod
    def calculate_particle_forces_vectorized(x, f, n, xn, m1, m2, m3, 
                                           acceleration_particle, tmpdfind, nnm1,
                                           mm1rs2, mm2rs2, mm3rs2, c3n, pn1):
        """
        Vectorized calculation of particle forces for N-body simulation.
        
        Parameters:
        -----------
        x : np.array
            Particle positions and velocities [n+1, 6]
        f : np.array
            Output force array [n+1, 6]
        n : int
            Number of particles
        xn : np.array
            Last particle (perturber) state [6]
        m1, m2, m3 : float
            Galaxy masses
        acceleration_particle : np.array
            Interpolation table for accelerations
        tmpdfind : float
            Scaling factor for force interpolation
        nnm1 : int
            Maximum index for interpolation table
        mm1rs2, mm2rs2, mm3rs2 : float
            Scaled mass parameters
        c3n : np.array
            Dynamical friction coefficients
        pn1 : int
            Index for dynamical friction application
        """
        # Extract perturber position
        xp, yp, zp = xn[0], xn[1], xn[2]
        tmp5 = math.sqrt(xp * xp + yp * yp + zp * zp)
        
        # vectorized distance calculations
        # distance between the companion and the particle
        dx_comp = x[:, 0] - xp
        dy_comp = x[:, 1] - yp
        dz_comp = x[:, 2] - zp
        r22d_vals = np.sqrt(dx_comp * dx_comp + dy_comp * dy_comp + dz_comp * dz_comp)
        
        # distance between the main galaxy and the particle
        r21d_vals = np.sqrt(x[:, 0] * x[:, 0] + x[:, 1] * x[:, 1] + x[:, 2] * x[:, 2])
        
        # vectorized index calculation with clipping
        iv1_vals = np.clip((r21d_vals * tmpdfind).astype(int), 0, nnm1)
        iv2_vals = np.clip((r22d_vals * tmpdfind).astype(int), 0, nnm1)
        
        # Get accelerations from interpolation table
        aa1_vals = acceleration_particle[iv1_vals] * mm1rs2
        aa2_vals = acceleration_particle[iv2_vals] * mm2rs2
        aa3_val = acceleration_particle[np.clip(int(tmp5 * tmpdfind), 0, nnm1)] * mm3rs2
        
        # Calculate force components
        tmp1_vals = aa1_vals / r21d_vals
        tmp2_vals = aa2_vals / r22d_vals
        tmp3_val = aa3_val / tmp5
        
        # Apply dynamical friction
        v1 = math.sqrt(xn[3] * xn[3] + xn[4] * xn[4] + xn[5] * xn[5])
        tv1 = 1.0 / v1 if v1 != 0 else 0
        c3tv_vals = c3n * tv1
        
        # Set velocities
        f[:, 0] = x[:, 3]
        f[:, 1] = x[:, 4]
        f[:, 2] = x[:, 5]
        
        # Calculate accelerations
        f[:, 3] = (tmp1_vals * x[:, 0] + tmp2_vals * (x[:, 0] - xn[0]) + 
                   tmp3_val * xn[0] - xn[3] * c3tv_vals)
        f[:, 4] = (tmp1_vals * x[:, 1] + tmp2_vals * (x[:, 1] - xn[1]) + 
                   tmp3_val * xn[1] - xn[4] * c3tv_vals)
        f[:, 5] = (tmp1_vals * x[:, 2] + tmp2_vals * (x[:, 2] - xn[2]) + 
                   tmp3_val * xn[2] - xn[5] * c3tv_vals)
        
        # fix last particle to prevent NaN errors
        if n > 0:
            f[n-1, 3] = (tmp1_vals[n-1] * x[n-1, 0] + aa2_vals[n-1]/1.0 * (x[n-1, 0] - xn[0]) + 
                          tmp3_val * xn[0] - xn[3] * c3tv_vals[n-1])
            f[n-1, 4] = (tmp1_vals[n-1] * x[n-1, 1] + aa2_vals[n-1]/1.0 * (x[n-1, 1] - xn[1]) + 
                          tmp3_val * xn[1] - xn[4] * c3tv_vals[n-1])
            f[n-1, 5] = (tmp1_vals[n-1] * x[n-1, 2] + aa2_vals[n-1]/1.0 * (x[n-1, 2] - xn[2]) + 
                          tmp3_val * xn[2] - xn[5] * c3tv_vals[n-1])
    
    @staticmethod
    def calculate_dynamical_friction(v1, df_sigma, df_rho, m2, lnl, sqrtpi):
        """
        Calculate dynamical friction coefficients.
        
        Parameters:
        -----------
        v1 : float
            Velocity magnitude
        df_sigma : float
            Velocity dispersion
        df_rho : float
            Local density
        m2 : float
            Perturber mass
        lnl : float
            Coulomb logarithm
        sqrtpi : float
            Square root of pi
        
        Returns:
        --------
        tuple : (c1, c2)
            Dynamical friction coefficients
        """
        if v1 == 0:
            return 0, 0
            
        xvalue = v1 / df_sigma
        c1 = ForceCalculations.erf(xvalue) - 2.0 * xvalue / sqrtpi * math.exp(-xvalue * xvalue)
        c2 = 4.0 * math.pi * m2 * lnl / (v1 * v1)
        
        return c1, c2
    
    @staticmethod
    def erf(z):
        """
        Computes the error function using Chebyshev fitting formula.
        
        Parameters:
        -----------
        z : float
            Input value
            
        Returns:
        --------
        float : Error function value
        """
        t = 1.0 / (1.0 + 0.5 * math.fabs(z))

        # use Horner's method
        ans = 1.0 - t * math.exp(
            -z * z
            - 1.26551223
            + t
            * (
                1.00002368
                + t
                * (
                    0.37409196
                    + t
                    * (
                        0.09678418
                        + t
                        * (
                            -0.18628806
                            + t
                            * (0.27886807 + t * (-1.13520398 + t * (1.48851587 + t * (-0.82215223 + t * (0.17087277)))))
                        )
                    )
                )
            )
        )
        if z >= 0:
            return ans
        else:
            return -ans