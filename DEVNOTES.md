# MonteForge — DEVNOTES

High-performance Monte Carlo simulation framework in C++17 (no external deps except standard library + CMake).

## Build / Test
mkdir -p build && cd build && cmake .. -DCMAKE_BUILD_TYPE=Release && make -j$(nproc) && ./monteforge_tests
Always produces "0 FAIL ALL GREEN".

Dockerfile in environment/ uses gcc:13.3 exact per REPO_PASSING_CRITERIA.

## Module Overview (src/ + include/monteforge/)

- **types.hpp, error.hpp, math_utils.hpp, util.hpp, config.hpp**: Core scalars, error, fast norm cdf/icdf, stats helpers (mean/var/skew/kurt/correlate), Timer, Config.
- **rng/**: 4 engines (Pcg64, Xoshiro256**, SplitMix64, Philox4x64-7 counter), jump for substreams, make_parallel_streams, leapfrog. Factory. ~ high quality reproducible parallel sampling.
- **dist/**: Distribution base + Uniform, Exponential, Normal (Box-Muller), LogNormal, StudentT, Gamma (Marsaglia), Poisson. make_distribution + inverse_cdf sampler.
- **qmc/**: Halton (radical inverse, primes), Sobol (direction number tables for low-d), scramble hook, discrepancy proxy.
- **stats/**: Summary (mean/var/skew/kurt/min/max), Histogram, normal_ci, ks_statistic, autocorr.
- **variance/**: antithetic_pair, control_variate (beta regression), stratified_mean, importance, common_rn.
- **process/**: StochasticProcess base, GBM (exact drift+vol step), Heston (Euler-ish), MertonJD (jumps), OU/CIR helpers. Path {t,s}.
- **pricer/**: black_scholes_call/put (closed form oracles), european_mc, asian (arith/geo), barrier (up/down in/out), lookback, greeks_fd (stub), mc_var/cvar, payoff helpers, put_call_parity.
- **parallel/**: ThreadPool (std::thread + queue), parallel_for, run_parallel_mc (with stream management).
- **io/**: CSV, binary results (with seed), JSON summary, checkpoint with CRC32 + magic (write/load roundtrip safe).
- **analysis/**: convergence_rate, effective_sample_size (AR1), generate_report + file writer.

## Cross-cutting
Changing RNG engine or jump policy affects all parallel, VR, QMC, pricer reproducibility.
Process path format is consumed by all pricers and risk.
Stats and variance share the same sample vectors for oracles.

## Task Writing Notes (for silver 20+ tasks)
- Flagship areas (rng, dist, qmc, variance, process, pricer, parallel, stress) have dedicated heavy test_*.cpp + *_extra.
- Oracles: BS closed form, put-call parity, mean convergence, variance reduction ratios, KS, ESS, 1M path stress.
- Never touch "rest of library" in silver solve.sh — only listed files.
- All public simulate / sample / price functions have statistical oracles in tests.

## History & Submit
See REPO_PASSING_CRITERIA.md. Root ~2025-11, spread with --date across 7+ months, 20+ meaty + many micro, realistic messages, full .git in zip, environment/Dockerfile exact, 0 FAIL always.

## Current State (as of last edit)
Core LOC growing toward 15k (src+include). 39+ test files. Continuous 0 FAIL. Submit ready after final volume waves.
