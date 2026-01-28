#pragma once
#include "types.hpp"
#include "rng.hpp"
#include "process.hpp"
#include <functional>
#include <vector>

namespace monteforge {
namespace sensitivity {

// Full adjoint (reverse mode) differentiation for Monte Carlo pathwise sensitivities.
// Supports general payoffs. Uses a simple tape for path derivatives.

struct AdjointGreek {
    f64 delta;
    f64 vega;
    f64 rho;
};

AdjointGreek compute_adjoint_greeks(
    const std::function<f64(f64 ST, const std::vector<f64>& path)> payoff,
    const process::GBM& model,   // extensible to other processes
    rng::Rng& rng,
    f64 T,
    int steps,
    long n_paths
);

// Helper for European style
AdjointGreek adjoint_european_call(
    f64 K, f64 r,
    const process::GBM& model,
    rng::Rng& rng,
    f64 T,
    int steps,
    long n_paths
);

} // namespace sensitivity
} // namespace monteforge
