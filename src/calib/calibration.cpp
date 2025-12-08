#include "monteforge/calib.hpp"
#include "monteforge/math_utils.hpp"
#include "monteforge/process.hpp"
#include <algorithm>
#include <cmath>
#include <vector>

namespace monteforge {
namespace calib {

static f64 clamp(f64 x, f64 lo, f64 hi) { return std::max(lo, std::min(hi, x)); }

CalibResult calibrate(const CalibProblem& problem, int max_iters, f64 tol) {
    CalibResult res;
    res.params = problem.initial_params;
    res.iterations = 0;
    res.converged = false;

    int n = res.params.size();
    if (n == 0) return res;

    f64 lambda = 1.0;
    f64 prev_obj = 1e100;

    for (int it = 0; it < max_iters; ++it) {
        res.iterations = it + 1;
        f64 obj = problem.objective(res.params);
        if (std::abs(obj - prev_obj) < tol) {
            res.converged = true;
            break;
        }
        prev_obj = obj;

        // Simple gradient free-ish LM approximation: finite diff Jacobian + damping
        std::vector<f64> grad(n, 0.0);
        f64 eps = 1e-5;
        for (int j=0; j<n; ++j) {
            std::vector<f64> p1 = res.params;
            p1[j] += eps;
            f64 o1 = problem.objective(p1);
            grad[j] = (o1 - obj) / eps;
        }

        // Update with damping
        for (int j=0; j<n; ++j) {
            f64 step = - grad[j] / (lambda + 1.0);
            res.params[j] = clamp(res.params[j] + step, problem.lower_bounds[j], problem.upper_bounds[j]);
        }

        lambda *= 0.8; // reduce damping
        if (lambda < 1e-8) lambda = 1e-8;
    }

    res.objective_value = problem.objective(res.params);
    return res;
}

CalibProblem make_heston_calib_problem(
    const std::vector<f64>& market_prices,
    const std::vector<f64>& strikes,
    const std::vector<f64>& expiries,
    f64 S0, f64 r,
    long paths_per_price
) {
    CalibProblem prob;
    prob.initial_params = {0.04, 1.5, 0.04, 0.3, -0.7}; // v0, kappa, theta, sigma, rho
    prob.lower_bounds = {0.001, 0.1, 0.001, 0.01, -0.99};
    prob.upper_bounds = {0.5, 10.0, 0.5, 2.0, 0.99};

    prob.objective = [=](const std::vector<f64>& p) -> f64 {
        if (p.size() < 5) return 1e100;
        f64 v0 = p[0], kappa = p[1], theta = p[2], sig = p[3], rho = p[4];
        f64 sum_sq = 0.0;
        for (size_t i=0; i<market_prices.size(); ++i) {
            process::Heston hest(S0, v0, kappa, theta, sig, rho);
            // simple MC price using 1 step for speed in calib
            rng::Xoshiro256 local_rng(0x1234 + i);
            f64 price = 0.0;
            for (long j=0; j<paths_per_price; ++j) {
                auto path = hest.simulate(local_rng, expiries[i], 4);
                f64 ST = path.s.back();
                price += std::max(ST - strikes[i], 0.0);
            }
            price = price / paths_per_price * std::exp(-r * expiries[i]);
            f64 err = price - market_prices[i];
            sum_sq += err * err;
        }
        return sum_sq / std::max(1ul, market_prices.size());
    };
    return prob;
}

} // namespace calib
} // namespace monteforge
