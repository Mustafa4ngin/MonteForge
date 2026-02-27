#pragma once
#include "types.hpp"
#include <functional>
#include <vector>

namespace monteforge {
namespace solver {

struct OptResult {
    std::vector<f64> x;
    f64 fval;
    int iters;
    bool success;
};

OptResult levenberg_marquardt(
    const std::function<f64(const std::vector<f64>&)> &f,
    const std::vector<f64>& x0,
    const std::vector<f64>& lb,
    const std::vector<f64>& ub,
    int maxit = 100,
    f64 tol = 1e-8
);

} // namespace solver
} // namespace monteforge
