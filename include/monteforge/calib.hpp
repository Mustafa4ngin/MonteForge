#pragma once
#include "types.hpp"
#include "rng.hpp"
#include "pricer.hpp"
#include <functional>
#include <vector>

namespace monteforge {
namespace calib {

struct CalibProblem {
    std::function<f64(const std::vector<f64>& params)> objective; // MC price error or implied vol error
    std::vector<f64> initial_params;
    std::vector<f64> lower_bounds;
    std::vector<f64> upper_bounds;
};

struct CalibResult {
    std::vector<f64> params;
    f64 objective_value;
    int iterations;
    bool converged;
};

// Levenberg-Marquardt style optimizer for model calibration using MC pricer as black box
CalibResult calibrate(const CalibProblem& problem, int max_iters = 50, f64 tol = 1e-6);

// Helper to build a problem for e.g. fitting Heston params to a set of option prices
CalibProblem make_heston_calib_problem(
    const std::vector<f64>& market_prices,
    const std::vector<f64>& strikes,
    const std::vector<f64>& expiries,
    f64 S0, f64 r,
    long paths_per_price = 20000
);

} // namespace calib
} // namespace monteforge
