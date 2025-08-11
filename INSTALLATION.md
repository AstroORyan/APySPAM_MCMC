# APySPAM_MCMC Installation Guide

This guide will help you set up the conda environment for the optimized APySPAM_MCMC galaxy simulation package.

## Prerequisites

- [Anaconda](https://www.anaconda.com/products/distribution) or [Miniconda](https://docs.conda.io/en/latest/miniconda.html) installed on your system

## Installation Steps

### 1. Create the Conda Environment

Navigate to the project directory and create the environment:

```bash
cd APySPAM_MCMC
conda env create -f environment.yml
```

### 2. Activate the Environment

```bash
conda activate apyspam_mcmc
```

### 3. Verify Installation

Test that all packages are installed correctly:

```bash
python -c "import numpy; import emcee; import astropy; import matplotlib; import pandas; import corner; print('All packages imported successfully!')"
```

### 4. Test the Optimized Code

Run a quick test to verify the modular components work:

```bash
python -c "from galaxy_components import GalaxyComponents; from force_calculations import ForceCalculations; from mcmc_utilities import MCMCUtilities; print('All optimized modules imported successfully!')"
```

## Package Versions

The environment includes:

- **Python 3.9**: Base interpreter
- **NumPy ≥1.21.0**: Vectorized operations (critical for performance)
- **SciPy ≥1.7.0**: Scientific computing functions
- **Matplotlib ≥3.4.0**: Plotting and visualization
- **Pandas ≥1.3.0**: Data analysis and CSV handling
- **Astropy ≥4.0.0**: Astronomical data structures and cosmology
- **emcee ≥3.0.0**: MCMC sampling
- **corner ≥2.2.0**: Corner plots for parameter estimation
- **H5Py ≥3.0.0**: HDF5 file format support
- **PyTables ≥3.6.0**: Hierarchical datasets
- **Numba ≥0.54.0**: JIT compilation for additional speedup
- **Pytest ≥6.0.0**: Testing framework
- **Jupyter ≥1.0.0**: Interactive notebooks

## Performance Settings

The environment sets optimal threading for numerical operations:
- `OMP_NUM_THREADS=4`
- `MKL_NUM_THREADS=4` 
- `NUMEXPR_NUM_THREADS=4`

Adjust these values based on your CPU cores for optimal performance.

## Troubleshooting

### Common Issues

1. **Environment creation fails**: 
   - Ensure conda is up to date: `conda update conda`
   - Try creating with specific Python version: `conda create -n apyspam_mcmc python=3.9`

2. **Import errors**:
   - Make sure you're in the project directory: `cd APySPAM_MCMC/APySPAM_MCMC`
   - Verify environment is activated: `conda info --envs`

3. **Performance issues**:
   - Check NumPy installation uses optimized BLAS: `python -c "import numpy; numpy.show_config()"`
   - Monitor CPU usage during MCMC runs

### Optional MPI Support

For large-scale parallel MCMC (multiple nodes):

```bash
conda install -c conda-forge mpi4py
```

Then run MCMC with MPI:
```bash
mpirun -n 4 python Run_MCMC.py
```

## Next Steps

1. **Test with sample data**: Run a small MCMC chain to verify performance improvements
2. **Benchmark**: Compare runtimes with the original code
3. **Scale up**: Use the optimized code for production runs

The vectorized code should show:
- 10-100x speedup in galaxy model initialization
- 5-20x speedup in MCMC force calculations
- Reduced memory usage and better cache efficiency

## Support

For issues specific to the optimization work, check:
1. `OPTIMIZATION_GUIDE.md` - Performance improvements documentation
2. Individual module docstrings for function-specific help
3. Git history for implementation details

Happy galaxy modeling! 🌌