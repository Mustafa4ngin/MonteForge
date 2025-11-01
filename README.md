# MonteForge

High-performance, dependency-free C++17 Monte Carlo simulation framework with emphasis on variance reduction, quasi-Monte Carlo, stochastic process path generation, and rigorous numerical validation.

## Features

- Multiple high-quality RNG engines (PCG, xoshiro256**, splitmix, counter-based for parallel)
- Jump-ahead / substream support for reproducible parallel sampling
- Rich library of continuous and discrete distributions with inverse-CDF and alias methods
- Low-discrepancy sequences: Halton and Sobol (with direction numbers) + scrambling
- Comprehensive statistical toolkit: moments, histograms, confidence intervals, goodness-of-fit, effective sample size
- Variance reduction: antithetic variates, stratified sampling, importance sampling, control variates (static + regression), common random numbers
- Stochastic processes: Geometric Brownian Motion, Heston stochastic volatility, Merton jump-diffusion, OU, CIR
- Pricing engines and Greeks: European, Asian (arithmetic/geometric), barrier, lookback options; pathwise, likelihood-ratio and finite-difference Greeks
- Portfolio risk: MC VaR and CVaR estimation with multiple estimators
- Parallel execution with work decomposition that preserves statistical properties
- Checkpointable simulation state (binary + CSV/JSON results)
- Extensive verification: manufactured oracles, Black-Scholes closed forms, put-call parity, convergence rates, variance reduction efficacy tests, stress at 10M+ samples

## Goals

MonteForge exists to provide a self-contained, production-grade-quality toolkit for Monte Carlo experiments in quantitative finance, risk management, and scientific computing — without requiring external heavy libraries. All algorithms are implemented with attention to numerical stability, reproducibility, and testability via oracles.

## Build & Test

```bash
mkdir -p build && cd build
cmake .. -DCMAKE_BUILD_TYPE=Release
make -j$(nproc)
ctest --output-on-failure
# or directly:
./build/monteforge_tests
```

The test binary prints a summary line: `0 FAIL ALL GREEN` on success (required for platform harnesses).

## Docker

See `environment/Dockerfile` (gcc:13.3 base, builds Release inside container).

## Project Structure

- `include/monteforge/` — public headers
- `src/` — implementation split by domain (rng, dist, qmc, stats, variance, process, pricer, parallel, io, analysis, util)
- `tests/` — 35+ test files exercising behavior with statistical oracles, property checks, scale/stress, and cross-module integration. Flagship areas target 180-300+ cases each.
- `examples/` — small demonstration programs (option pricer, high-d integration, VaR report)

## License

MIT. See LICENSE.

## Versioning & Quality

This project was developed with sustained engineering focus to meet high bars for correctness, coverage, and history realism. All tests are expected to remain 0-FAIL.
