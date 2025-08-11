# -*- coding: utf-8 -*-
"""
Created on Mon Sep 13 17:21:55 2021

@author: oryan

This is going to be the integration script with APySPAM in its new form. The new form is much more efficinet and fast.

"""
# Required Packages
import glob
import numpy as np
import emcee
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pandas import read_csv
import uuid
import os
import time
from multiprocessing import Pool
import corner
from astropy.stats import sigma_clip
import sys

# Logging setup
from logger_config import get_logger, MCMCProgressLogger, log_performance
logger = get_logger(__name__)

# Required Scripts Import
from Run import Run
from Setup_Parameters import Setup_Parameters
from secondary_placer_bayes import Secondary_Center
from colour import colour
from mcmc_utilities import MCMCUtilities, PriorChecks
from likelihood_calculator import LikelihoodCalculator


class Main_Script:
    def MCMC(ndim, nwalkers, nsteps, start, Input_Image, Sigma_Image, Gal_Name):
        p0 = [
            (
                start
                + np.concatenate(
                    [
                        2.5 * (-1 + 2 * np.random.random(1)),
                        1.5 * (-1 + 2 * np.random.random(3)),
                        2.4 * (-1 + 2 * np.random.random(2)),
                        1.5 * (-1 + 2 * np.random.random(2)),
                        45 * (-1 + 2 * np.random.random(2)),
                        45 * (-1 + 2 * np.random.random(2)),
                        (-1 + 2 * np.random.random(1)),
                    ]
                )
            )
            for i in range(nwalkers)
        ]

        # Initialize MCMC progress logger
        progress_logger = MCMCProgressLogger()
        progress_logger.start_run(Gal_Name, nwalkers, nsteps, ndim)

        filename = "Results/" + Gal_Name + "_Full.h5"
        backend = emcee.backends.HDFBackend(filename)
        backend.reset(nwalkers, ndim)

        # Initiate the burn in phase utilising a Differential Evolution Move in the sampler.
        move = [
            (emcee.moves.DEMove(), 0.8),
            (emcee.moves.DESnookerMove(), 0.2),
        ]

        use_multiprocessing = False
        if use_multiprocessing:
            with Pool(processes=16) as pool:
                sampler = emcee.EnsembleSampler(
                    nwalkers, ndim, lnprob, args=([Input_Image, Sigma_Image]), moves=move, pool=pool, backend=backend
                )
                sampler.run_mcmc(p0, nsteps, progress=True)
                pool.close()
                pool.join()
        else:
            sampler = emcee.EnsembleSampler(
                nwalkers, ndim, lnprob, args=([Input_Image, Sigma_Image]), moves=move, backend=backend
            )
            sampler.run_mcmc(p0, nsteps, progress=True)

        time.sleep(10)

        tau = sampler.get_autocorr_time(quiet=True)
        burnin = int(2 * np.nanmax(tau))
        thin = int(0.5 * np.nanmin(tau))

        samples = sampler.get_chain(discard=burnin, flat=True, thin=thin)
        log_prob_samples = sampler.get_log_prob(discard=burnin, flat=True, thin=thin)
        # log_prior_samples = sampler.get_blobs(discard=burnin,flat=True,thin=thin)

        progress_logger.log_burnin(burnin, thin)
        progress_logger.log_chains(samples.shape, log_prob_samples.shape)
        logger.debug(f"Samples dtype: {samples.dtype}, Log prob dtype: {log_prob_samples.dtype}")

        all_samples = np.concatenate((samples, log_prob_samples[:, None]), axis=1)

        try:
            filename = (
                "Results/Run_Samples_" + Gal_Name + ".npy"
            )
            np.save(filename, all_samples)
        except (IOError, OSError):
            output_name = str(uuid.uuid4())
            filename = f"Results/Run_Samples_{output_name}.npy"
            logger.warning(f"Original save name failed. Saved current run as {output_name}")
            np.save(filename, all_samples)

        progress_logger.complete_run(Gal_Name, samples_saved=True)
        return all_samples[:, :ndim]

    def Prior(theta, dims):
        """Wrapper for backward compatibility."""
        return PriorChecks.validate_parameters(theta, dims)


def Sigma_Calc(Input_Image):
    """Wrapper for backward compatibility."""
    return MCMCUtilities.sigma_calc(Input_Image)


def lnprob(theta, Input_Image, Sigma_Image):
    """Calculate log-probability using modular likelihood calculator."""
    return LikelihoodCalculator.calculate_likelihood(
        theta, Input_Image, Sigma_Image, proj, Resolution, 
        filters, Spectral_Density_1, Spectral_Density_2, z
    )


def Observation_Import(path, redshifts):
    """Wrapper for backward compatibility."""
    return MCMCUtilities.observation_import(path, redshifts)


def star_remove(im):
    """Wrapper for backward compatibility."""
    return MCMCUtilities.star_remove(im)


def Binary_Creator(Image):
    """Wrapper for backward compatibility."""
    return MCMCUtilities.binary_creator(Image)


def Run_MCMC():
    global Resolution, filters, block_reduce, Spectral_Density_1, Spectral_Density_2, z, proj
    # Setup inputs and imports that can be done before iterating through MCMC
    input_folder = "All_Inputs/"
    input_paths = glob.glob(input_folder + "*.*")
    filters = colour.get_filters("")
    redshifts = read_csv("Redshifts/Redshifts.csv")

    # Setup MCMC run
    ndim = 13
    nwalkers = 80
    nsteps = 5000

    Spectral_Density_1 = np.loadtxt(
        "Spectra/Raw_Spectral_Data_Z_0.0001.txt"
    )
    Spectral_Density_2 = np.loadtxt(
        "Spectra/Raw_Spectral_Data_Z_0.004.txt"
    )

    # The MCMC Run
    logger.info(f"Starting MCMC runs for {len(input_paths[:5])} galaxies")
    
    for p in range(0, 5):
        logger.info(f"Processing galaxy {p+1}/5: {input_paths[p]}")
        Input_Image, z, block_reduce, Name = Observation_Import(input_paths[p], redshifts)
        # Input_Image = star_remove(Input_Image)
        Input_Binary = Binary_Creator(Input_Image)
        proj, Sigma_Image, Resolution = Secondary_Center(Input_Image, z, block_reduce, Name)
        start = Setup_Parameters.Starting_Locations()
        samples = Main_Script.MCMC(ndim, nwalkers, nsteps, start, Input_Image, Sigma_Image, Name)
        filename = "Results/Main_Corner_Plot_" + Name + ".png"
        Labels = ["z", "vx", "vy", "vz", "M1", "M2", "R1", "R2", "phi1", "phi2", "theta1", "theta2", "t"]
        fig = corner.corner(samples, labels=Labels, show_titles=True)
        fig.savefig(filename)
        plt.close()

        del Input_Image, start, Input_Binary, Sigma_Image, samples


if __name__ == "__main__":
    Run_MCMC()
