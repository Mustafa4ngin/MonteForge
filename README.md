# MonteForge

A modern C++17 header-only library for Monte Carlo simulation and pricing in quantitative finance.

## Features

- Stochastic processes: GBM, Heston (full truncation), Merton JD (exact compensator), SABR, Bates, Local Vol, Rough Vol, OU/CIR.
- RNG: Xoshiro256, PCG64, Philox, SplitMix with jump and parallel stream support.
- Variance reduction: antithetic, stratified, importance sampling, control variates.
- QMC: Sobol (direction tables), Halton, Owen scrambling, Brownian bridge.
- Pricers: European, Asian, Barrier, Lookback, FFT (Carr-Madan with Heston characteristic function), LSM American, PDE (Crank-Nicolson).
- Greeks: pathwise, likelihood ratio, finite difference with common random numbers.
- Risk and XVA: portfolio CVA/DVA with collateral and netting, PFE, CVaR, copula-based wrong-way risk.
- Calibration: robust Levenberg-Marquardt with backtracking for Heston/SABR smiles.
- Statistics and UQ: bootstrap (BCa), Jarque-Bera, Anderson-Darling, ESS, convergence diagnostics, MLMC.
- Parallel: thread pool with work-stealing and leapfrog streams for reproducibility.
- IO: binary results, CSV, JSON summaries, checkpointing with CRC.

## Requirements

- C++17 compiler (tested with GCC 13.3)
- CMake 3.14+

## Build

```bash
mkdir build && cd build
cmake .. -DCMAKE_BUILD_TYPE=Release
make -j
```

## Run tests

```bash
./monteforge_tests
```

## Example

```cpp
#include "monteforge/process.hpp"
#include "monteforge/rng.hpp"
#include "monteforge/pricer.hpp"

using namespace monteforge;

int main() {
    rng::Xoshiro256 rng(42);
    process::Heston hest(100.0, 0.04, 1.5, 0.04, 0.3, -0.7);
    auto path = hest.simulate(rng, 1.0, 64);
    // price etc.
    return 0;
}
```

## License

MIT
