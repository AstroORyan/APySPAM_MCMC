# -*- coding: utf-8 -*-
"""
Force Calculations Module

This module contains optimized force calculation functions for N-body simulations,
including vectorized particle force calculations and dynamical friction.
Supports NBIModel, SPMModel, and MONDModel force calculations.

Author: David O'Ryan (refactored)
Date: 2025
"""
import math
import numpy as np


class ForceCalculations:
    """
    Class containing static methods for force calculations.
    Supports NBIModel (N-body interpolated), SPMModel (softened point mass), 
    and MONDModel (MOND gravity) force models.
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
    
    @staticmethod
    def calculate_spm_forces(x, f, n, xn, m1, m2, m3, eps1, eps2):
        """
        Calculate forces using Softened Point Mass (SPM) model.
        This model treats galaxies as point masses with softening.
        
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
        eps1, eps2 : float
            Softening parameters (squared)
        """
        # Extract perturber position
        xp, yp, zp = xn[0], xn[1], xn[2]
        
        tmp4 = xp * xp + yp * yp + zp * zp  # r2n
        tmp5 = math.sqrt(tmp4)  # rn
        tmp4_accel = -m3 / (tmp4 + eps2)
        
        # Vectorized distance calculations
        tmp1 = x[:, 0] - xp
        tmp2 = x[:, 1] - yp
        tmp3 = x[:, 2] - zp
        r22 = tmp1 * tmp1 + tmp2 * tmp2 + tmp3 * tmp3
        
        tmp1 = x[:, 0]
        tmp2 = x[:, 1]
        tmp3 = x[:, 2]
        
        r21 = tmp1 * tmp1 + tmp2 * tmp2 + tmp3 * tmp3
        r2 = np.sqrt(r22)
        r1 = np.sqrt(r21)
        
        # Calculate accelerations
        a1 = -m1 / (r21 + eps1)
        a2 = -m2 / (r22 + eps2)
        a3 = np.full(n, tmp4_accel)
        
        # Prevent NaN errors at the location of the second mass
        if n > 0:
            r2[n - 1] = 1.0
        
        # Calculate force components
        tmp1_vals = a1 / r1
        tmp2_vals = a2 / r2
        tmp3_val = a3[0] / tmp5
        
        # Set velocities
        f[:, 0] = x[:, 3]
        f[:, 1] = x[:, 4]
        f[:, 2] = x[:, 5]
        
        # Calculate accelerations
        f[:, 3] = tmp1_vals * x[:, 0] + tmp2_vals * (x[:, 0] - xn[0]) + tmp3_val * xn[0]
        f[:, 4] = tmp1_vals * x[:, 1] + tmp2_vals * (x[:, 1] - xn[1]) + tmp3_val * xn[1]
        f[:, 5] = tmp1_vals * x[:, 2] + tmp2_vals * (x[:, 2] - xn[2]) + tmp3_val * xn[2]
    
    @staticmethod
    def calculate_mond_forces(x, f, n, xn, m1, m2, m3, eps1, eps2, A0):
        """
        Calculate forces using Modified Newtonian Dynamics (MOND) model.
        This model modifies Newtonian gravity at low accelerations.
        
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
        eps1, eps2 : float
            Softening parameters (squared)
        A0 : float
            MOND acceleration constant
        """
        SQRT2INV = 1.0 / math.sqrt(2.0)
        
        # Extract perturber position
        xp, yp, zp = xn[0], xn[1], xn[2]
        
        tmp4 = xp * xp + yp * yp + zp * zp  # r2n
        tmp5 = math.sqrt(tmp4)  # rn
        tmp4_accel = -m3 / (tmp4 + eps2)
        
        # Vectorized distance calculations
        tmp1 = x[:, 0] - xp
        tmp2 = x[:, 1] - yp
        tmp3 = x[:, 2] - zp
        r22 = tmp1 * tmp1 + tmp2 * tmp2 + tmp3 * tmp3
        
        tmp1 = x[:, 0]
        tmp2 = x[:, 1]
        tmp3 = x[:, 2]
        
        r21 = tmp1 * tmp1 + tmp2 * tmp2 + tmp3 * tmp3
        r2 = np.sqrt(r22)
        r1 = np.sqrt(r21)
        
        # Calculate Newtonian accelerations
        a1 = -m1 / (r21 + eps1)
        a2 = -m2 / (r22 + eps2)
        a3 = np.full(n, tmp4_accel)
        
        # Apply MOND modifications
        mondtmp = 2.0 * A0 / a1
        mondtmp = np.sqrt(1.0 + np.sqrt(1.0 + mondtmp * mondtmp))
        a1 = a1 * SQRT2INV * mondtmp
        
        mondtmp = 2.0 * A0 / a2
        mondtmp = np.sqrt(1.0 + np.sqrt(1.0 + mondtmp * mondtmp))
        a2 = a2 * SQRT2INV * mondtmp
        
        mondtmp = 2.0 * A0 / a3
        mondtmp = np.sqrt(1.0 + np.sqrt(1.0 + mondtmp * mondtmp))
        a3 = a3 * SQRT2INV * mondtmp
        
        # Prevent NaN errors at the location of the second mass
        if n > 0:
            r2[n - 1] = 1.0
        
        # Calculate force components
        tmp1_vals = a1 / r1
        tmp2_vals = a2 / r2
        tmp3_val = a3[0] / tmp5
        
        # Set velocities
        f[:, 0] = x[:, 3]
        f[:, 1] = x[:, 4]
        f[:, 2] = x[:, 5]
        
        # Calculate accelerations
        f[:, 3] = tmp1_vals * x[:, 0] + tmp2_vals * (x[:, 0] - xn[0]) + tmp3_val * xn[0]
        f[:, 4] = tmp1_vals * x[:, 1] + tmp2_vals * (x[:, 1] - xn[1]) + tmp3_val * xn[1]
        f[:, 5] = tmp1_vals * x[:, 2] + tmp2_vals * (x[:, 2] - xn[2]) + tmp3_val * xn[2]
    
    @staticmethod
    def calculate_spm_circular_velocity(mass, r, rout, eps):
        """
        Calculate circular velocity for SPM model.
        
        Parameters:
        -----------
        mass : float
            Galaxy mass
        r : float
            Radius
        rout : float
            Scale radius (not used in SPM)
        eps : float
            Softening parameter
            
        Returns:
        --------
        float : Circular velocity
        """
        ftotal = mass / (r * r + eps)
        v = math.sqrt(ftotal * r)
        return v
    
    @staticmethod
    def calculate_mond_circular_velocity(mass, r, rout, eps, A0):
        """
        Calculate circular velocity for MOND model.
        
        Parameters:
        -----------
        mass : float
            Galaxy mass
        r : float
            Radius
        rout : float
            Scale radius (not used in basic MOND)
        eps : float
            Softening parameter
        A0 : float
            MOND acceleration constant
            
        Returns:
        --------
        float : Circular velocity
        """
        SQRT2INV = 1.0 / math.sqrt(2.0)
        
        ftotal = mass / (r * r + eps)
        tmp = 2.0 * A0 / ftotal
        ftotal = ftotal * SQRT2INV * math.sqrt(1.0 + math.sqrt(1.0 + tmp * tmp))
        v = math.sqrt(ftotal * r)
        return v
    
    @staticmethod
    def calculate_spm_secondary_acceleration(x, f, m1, m2, eps1, eps2):
        """
        Calculate acceleration for secondary galaxy in SPM model.
        
        Parameters:
        -----------
        x : np.array
            Position and velocity [6]
        f : np.array
            Output force array [6]
        m1, m2 : float
            Galaxy masses
        eps1, eps2 : float
            Softening parameters (squared)
        """
        r21 = x[0] * x[0] + x[1] * x[1] + x[2] * x[2]
        r1 = math.sqrt(r21)
        
        a1 = -m1 / (r21 + eps1)
        a2 = -m2 / (r21 + eps2)
        a_total = a1 + a2
        
        f[0] = x[3]
        f[1] = x[4]
        f[2] = x[5]
        f[3] = a_total * x[0] / r1
        f[4] = a_total * x[1] / r1
        f[5] = a_total * x[2] / r1
    
    @staticmethod
    def calculate_mond_secondary_acceleration(x, f, m1, m2, eps1, eps2, A0):
        """
        Calculate acceleration for secondary galaxy in MOND model.
        
        Parameters:
        -----------
        x : np.array
            Position and velocity [6]
        f : np.array
            Output force array [6]
        m1, m2 : float
            Galaxy masses
        eps1, eps2 : float
            Softening parameters (squared)
        A0 : float
            MOND acceleration constant
        """
        SQRT2INV = 1.0 / math.sqrt(2.0)
        
        r21 = x[0] * x[0] + x[1] * x[1] + x[2] * x[2]
        r1 = math.sqrt(r21)
        
        a1 = -m1 / (r21 + eps1)
        a2 = -m2 / (r21 + eps2)
        
        # Apply MOND modifications
        tmp = 2.0 * A0 / a1
        a1 = a1 * SQRT2INV * math.sqrt(1.0 + math.sqrt(1.0 + tmp * tmp))
        
        tmp = 2.0 * A0 / a2
        a2 = a2 * SQRT2INV * math.sqrt(1.0 + math.sqrt(1.0 + tmp * tmp))
        
        a_total = a1 + a2
        
        f[0] = x[3]
        f[1] = x[4]
        f[2] = x[5]
        f[3] = a_total * x[0] / r1
        f[4] = a_total * x[1] / r1
        f[5] = a_total * x[2] / r1