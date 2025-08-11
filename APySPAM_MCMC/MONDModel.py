# -*- coding: utf-8 -*-
"""
Created on Tue Aug 31 17:07:11 2021

@author: oryan
"""
import math
import numpy as np

from ForceModel import ForceModel
import Constants
from force_calculations import ForceCalculations

# This ForceModel represents a softened point-mass in a MOND potential.
SQRT2INV = 1.0 / math.sqrt(2.0)


class MONDModel(ForceModel):

    def __init__(self):

        # temporary storage arrays dependent on n
        self.r22 = []
        self.r21 = []
        self.r1 = 0
        self.r2 = 0
        self.rn = 0
        self.a1 = 0
        self.a2 = 0
        self.a3 = 0

        # temporary storage independent of n
        self.xn = [0, 0, 0, 0, 0, 0]
        self.xp = 0.0
        self.yp = 0.0
        self.zp = 0.0

        # force parameters
        self.params = None
        self.m1 = 0
        self.m2 = 0
        self.m3 = 0
        self.eps1 = 0
        self.eps2 = 0

    # Sets the simulation parameters to this model.
    def setParameters(self, p):
        self.params = p

        if p is not None:
            self.m1 = self.params.mass1
            self.m2 = self.params.mass2
            self.m3 = self.params.mass2
            self.eps1 = self.params.epsilon1 * self.params.epsilon1
            self.eps2 = self.params.epsilon2 * self.params.epsilon2

    # Initialize temporary storage.
    def initVars(self, n):
        self.r22 = np.zeros(n)
        self.r21 = np.zeros(n)
        self.r1 = np.zeros(n)
        self.r2 = np.zeros(n)
        self.rn = np.zeros(n)
        self.a1 = np.zeros(n)
        self.a2 = np.zeros(n)
        self.a3 = np.zeros(n)

        # self.r22 = [0]*n
        # self.r21 = [0]*n
        # self.r1 = [0]*n
        # self.r2 = [0]*n
        # self.rn = [0]*n
        # self.a1 = [0]*n
        # self.a2 = [0]*n
        # self.a3 = [0]*n

    # Cleanup temporary storage.
    def deallocateVars(self):
        self.r22 = None
        self.r21 = None
        self.r1 = None
        self.r2 = None
        self.rn = None
        self.a1 = None
        self.a2 = None
        self.a3 = None

    # Compute the circular velocity for a particle at a distance r from the specified mass.
    # The rout scale of the disk and softening length, eps, are provided.
    def circularVelocity(self, mass, r, rout, eps):
        return ForceCalculations.calculate_mond_circular_velocity(
            mass, r, rout, eps, Constants.A0
        )

    # For the given particle positions and velocities, calculate the accelerations.
    def diffeq(self, x, f):
        n = len(x)
        self.xn = x[n - 1][:]
        
        # Use modular MOND force calculation
        ForceCalculations.calculate_mond_forces(
            x, f, n, self.xn, self.m1, self.m2, self.m3, 
            self.eps1, self.eps2, Constants.A0
        )

    # Calculate the acceleration felt by the secondary galaxy in orbit around the primary.
    def diffq1(self, x, f):
        ForceCalculations.calculate_mond_secondary_acceleration(
            x, f, self.m1, self.m2, self.eps1, self.eps2, Constants.A0
        )
