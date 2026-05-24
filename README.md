# MonteForge

MonteForge is a high-performance, header-only C++17 library for Monte Carlo simulation, pricing, risk analysis, and uncertainty quantification in quantitative finance.

It provides production-grade implementations of stochastic processes, variance reduction techniques, quasi-Monte Carlo methods, analytic and numerical pricers, robust calibration, portfolio risk and XVA calculations, and statistical tools — all with an emphasis on numerical stability, reproducibility, and performance.

## Design Goals

- No external dependencies (pure standard C++17 + CMake).
- Numerical robustness first: full truncation, exact compensators, reflection, proper open-interval uniforms for ICDF.
- Reproducible parallelism via leapfrog/jump streams.
- Clear separation of concerns with extensive test oracles (closed forms, moments, convergence, variance reduction efficacy, stress cases).
- Suitable for both research prototyping and production risk engines.

## Key Features

### Stochastic Processes
- Geometric Brownian Motion with exact moments
- Heston stochastic volatility with Andersen full truncation + variance path extraction
- Merton jump-diffusion with exact compensator and compound Poisson jumps
- SABR (log-Euler with reflection)
- Bates (Heston + Merton jumps)
- Local volatility (Euler + linear interpolation on (S,t))
- Rough volatility (fractional driver)
- Ornstein-Uhlenbeck and CIR (exact Gaussian / full truncation)
- Multi-asset GBM with Cholesky correlation

### Random Number Generation & Sampling
- High-quality RNGs: Xoshiro256**, PCG64, Philox4x64, SplitMix64
- Jump and clone support for parallel substreams and leapfrog
- Inverse transform sampling with high-quality normal ICDF
- Alias sampler, gamma, beta, exponential, normal, student-t, etc.

### Variance Reduction & QMC
- Antithetic variates
- Stratified sampling (permutation and ICDF-based)
- Importance sampling
- Control variates
- Sobol (direction number tables) + Halton
- Owen scrambling and Brownian bridge

### Pricers & Greeks
- European, Asian (arithmetic), Barrier, Lookback
- FFT pricing via Carr-Madan with Heston characteristic function
- Longstaff-Schwartz LSM for American/Bermudan
- Crank-Nicolson finite difference PDE (1D)
- Pathwise, likelihood ratio, and finite-difference Greeks (common random numbers)

### Risk, XVA & Portfolio
- Potential future exposure (PFE)
- CVA/DVA with collateral and netting
- Full portfolio risk via Monte Carlo
- CVaR / Expected Shortfall
- Gaussian and Student-t copulas for correlation and wrong-way risk

### Calibration & Statistics
- Robust Levenberg-Marquardt with finite-difference gradients, adaptive damping, and backtracking line search
- Bootstrap (BCa with jackknife acceleration)
- Jarque-Bera, Anderson-Darling goodness-of-fit
- Effective sample size, convergence rate diagnostics
- Multi-level Monte Carlo (pilot + optimal allocation)

### Parallelism & IO
- Work-stealing thread pool
- Leapfrog RNG streams for perfect reproducibility
- Binary/CSV/JSON result writers with CRC
- Checkpointing support

## Requirements

- C++17 compiler (GCC 13.3+ recommended)
- CMake ≥ 3.14

## Building

```bash
mkdir build && cd build
cmake .. -DCMAKE_BUILD_TYPE=Release
make -j$(nproc)
```

The library builds as a static archive `libmonteforge.a`. Examples and the test suite are also built.

## Running Tests

```bash
./monteforge_tests
```

Tests emphasize oracles: exact solutions where available, moment matching, put-call parity, variance reduction factors, convergence rates, stress under extreme parameters (high volatility, high jumps, long horizons), and IO round-trips.

## Examples

See the `examples/` directory:

- `option_pricer.cpp` — basic pricing under Heston
- `highd_integration.cpp` — high-dimensional QMC integration
- `var_report.cpp` — portfolio risk and XVA reporting

Example usage:

```cpp
#include "monteforge/process.hpp"
#include "monteforge/rng.hpp"
#include "monteforge/pricer.hpp"

int main() {
    monteforge::rng::Xoshiro256 rng(42);
    monteforge::process::Heston model(100.0, 0.04, 1.5, 0.04, 0.3, -0.7);

    // Simulate paths
    auto path = model.simulate(rng, 1.0, 64);

    // FFT pricing example (Carr-Madan + Heston CF)
    std::vector<double> strikes = {90, 100, 110};
    auto prices = monteforge::pricer::full_fft_call_prices(100.0, 0.0, 1.0, strikes, model);
    return 0;
}
```

## Architecture Notes

- All processes derive from `StochasticProcess` with `simulate(rng, T, steps)` and optional `exact` / `variance_path`.
- RNG abstraction supports cloning and jumping for parallel and variance reduction use cases.
- Pricers and risk engines are model-agnostic where possible but exploit closed forms or characteristic functions when available.
- Statistics and analysis modules are designed for post-processing large simulation output with proper bootstrap and MLMC support.

## Performance

Release builds use aggressive optimization (`-O3 -march=native -ffast-math`). Hot paths (path simulation, RNG, ICDF) are highly tuned. See `PERFORMANCE_NOTES.md` for empirical observations on variance reduction, MLMC speedup, FFT vs MC, and parallel scaling.

## Limitations & Future Work

- 1D PDE only (2D Heston PDE is experimental)
- Local volatility surface calibration from market data is basic
- No GPU backend yet (CPU focus with excellent multi-threading)
- Some advanced rough vol and local vol schemes can require careful parameter regimes to avoid negatives (floors/reflection are applied)

## License

MIT

## References

Key techniques implemented from the literature:
- Andersen (2008) full truncation for Heston
- Carr-Madan (1999) FFT method
- Longstaff-Schwartz (2001) LSM
- Glasserman (2004) Monte Carlo Methods in Financial Engineering
- Various papers on robust calibration, BCa bootstrap, MLMC, etc.

Contributions and high-quality pull requests are welcome.
