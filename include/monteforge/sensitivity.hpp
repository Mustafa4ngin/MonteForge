#pragma once
#include "types.hpp"
#include "rng.hpp"
#include "process.hpp"
#include <functional>
#include <vector>

namespace monteforge {
namespace sensitivity {

struct GreekBundle {
    f64 delta;
    f64 gamma;
    f64 vega;
    f64 theta;
    f64 rho;
};

// Pathwise and Likelihood Ratio Greeks for general payoffs under a process
GreekBundle compute_greeks_pathwise(
    const std::function<f64(f64)>& payoff,
    const process::GBM& process, // example for GBM; extensible
    rng::Rng& rng,
    f64 T,
    long n_paths,
    f64 bump = 1e-4
);

// Adjoint mode skeleton (manual for MC paths)
GreekBundle compute_greeks_adjoint(
    const std::function<f64(f64)>& payoff,
    const process::GBM& process,
    rng::Rng& rng,
    f64 T,
    long n_paths
);

} // namespace sensitivity
} // namespace monteforge
