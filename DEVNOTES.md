# MonteForge Development Notes

## Core Design

- Header-only for easy integration.
- No external dependencies beyond the C++ standard library.
- Emphasis on numerical stability for MC (full truncation, reflection, compensators, proper RNG jump for parallel).
- Reproducible streams via leapfrog/jump for variance reduction and parallel work.

## Key Algorithms

- Heston variance: Andersen full truncation.
- Merton: exact drift compensator + compound Poisson.
- QMC: Sobol with precomputed direction numbers + optional scrambling.
- FFT pricing: Carr-Madan with Heston CF.
- Calibration: damped LM with line search on MC objective.
- MLMC: pilot + optimal allocation.
- Bootstrap: BCa with jackknife acceleration.

## Testing

Tests use a lightweight registry + assertion framework. Focus is on oracles (closed-form matches, moment checks, convergence rates, variance reduction factors, stress under extreme params).

## Performance

Release builds use -O3 -march=native -ffast-math. Hot paths are in process simulation and RNG.

## Future

- More local vol surface calibration from market data.
- 2D PDE for stochastic vol.
- GPU offload for path generation (optional).
