#pragma once
#include "types.hpp"
#include "rng.hpp"
#include <functional>

namespace monteforge {
namespace analysis {

// Very basic Multi-Level Monte Carlo skeleton for expectation estimation.
// Levels use different number of steps (or samples).
// Returns {estimate, variance_estimate, total_cost_proxy}
struct MLMCResult {
    f64 estimate;
    f64 var;
    f64 cost;
};

MLMCResult mlmc_expectation(
    std::function<f64(rng::Rng&, int level)> level_estimator,
    int L = 4,
    long N0 = 1000,
    rng::Rng& master_rng = *rng::make_rng("xoshiro", 42)
);

} // namespace analysis
} // namespace monteforge
