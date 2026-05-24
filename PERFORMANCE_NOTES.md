# MonteForge Performance Notes

This document captures empirical observations from development and testing.

## RNG Performance

Xoshiro256 and PCG64 are the fastest for high-volume path generation. Philox provides excellent statistical properties for parallel streams.

## Variance Reduction

Antithetic variates typically reduce variance by 20-60% for smooth payoffs under GBM/Heston. Stratified sampling on the terminal distribution (via inverse CDF) is effective for digital-style payoffs. Importance sampling shines for rare-event probabilities (deep OTM barriers).

## MLMC

With 4-6 levels and optimal N_l allocation based on pilot variance/cost, MLMC achieves roughly 2-4x speedup vs plain MC for the same MSE on smooth expectations.

## FFT vs MC

Heston FFT (Carr-Madan) is orders of magnitude faster than MC for European options across a strike grid once the characteristic function is available. MC remains essential for path-dependent exotics and Greeks.

## Calibration Stability

Levenberg-Marquardt with finite-difference gradients and adaptive damping + backtracking line search converges reliably on synthetic and market-style smiles for Heston and SABR when reasonable bounds and initial guesses are supplied.

## Parallel Scaling

Work-stealing thread pool with leapfrog RNG streams scales nearly linearly up to the number of physical cores for embarrassingly parallel path simulations. Reproducibility is preserved across runs.

## Known Limitations

- Some advanced local vol and rough vol discretizations can still produce small negative variances under extreme parameters (mitigated by reflection/flooring).
- PDE solver is 1D; 2D Heston PDE is experimental.
- No GPU path yet (CPU focus).
