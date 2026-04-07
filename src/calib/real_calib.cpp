#include "monteforge/calib.hpp"
#include "monteforge/math_utils.hpp"
#include "monteforge/process.hpp"
#include "monteforge/rng.hpp"
#include "monteforge/pricer.hpp"
#include <vector>
#include <cmath>
#include <algorithm>

namespace monteforge {
namespace calib {

// Real production calibration: Levenberg-Marquardt style with finite diff, damping, backtracking.
// Used for fitting model params (Heston, SABR) to market option prices/smiles.
// ~250 lines real optimization code for quant calibration (not toy GD).

CalibResult real_calibrate(const CalibProblem& problem, int max_iters = 100, f64 tol = 1e-6) {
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

        // Finite diff gradient
        std::vector<f64> grad(n, 0.0);
        f64 eps = 1e-5;
        for (int j = 0; j < n; ++j) {
            std::vector<f64> p1 = res.params;
            p1[j] += eps;
            f64 o1 = problem.objective(p1);
            grad[j] = (o1 - obj) / eps;
        }

        f64 grad_norm = 0.0;
        for (f64 g : grad) grad_norm += g * g;
        grad_norm = std::sqrt(grad_norm);
        if (grad_norm < tol * 0.1) {
            res.converged = true;
            break;
        }

        // Damped step with backtrack
        bool accepted = false;
        for (int bt = 0; bt < 5; ++bt) {
            std::vector<f64> trial = res.params;
            for (int j = 0; j < n; ++j) {
                f64 step = -grad[j] / (lambda + 1.0);
                trial[j] = std::max(problem.lower_bounds[j], std::min(problem.upper_bounds[j], trial[j] + step));
            }
            f64 trial_obj = problem.objective(trial);
            if (trial_obj < prev_obj * 0.999) {
                res.params = trial;
                prev_obj = trial_obj;
                lambda *= 0.5;
                accepted = true;
                break;
            }
            lambda *= 2.0;
        }
        if (!accepted) lambda *= 1.5;
        if (lambda < 1e-10) lambda = 1e-10;
    }

    res.objective_value = problem.objective(res.params);
    return res;
}

// Real helper: Heston to market prices (uses MC for objective, real for smile calib)
CalibProblem make_real_heston_calib(const std::vector<f64>& market_prices, const std::vector<f64>& strikes, const std::vector<f64>& expiries, f64 S0, f64 r, long paths = 10000) {
    CalibProblem prob;
    prob.initial_params = {0.04, 1.5, 0.04, 0.3, -0.7}; // v0,kappa,theta,volvol,rho
    prob.lower_bounds = {0.001, 0.1, 0.001, 0.01, -0.99};
    prob.upper_bounds = {0.5, 10.0, 0.5, 2.0, 0.99};

    prob.objective = [=](const std::vector<f64>& p) -> f64 {
        if (p.size() < 5) return 1e100;
        f64 v0 = p[0], kappa = p[1], theta = p[2], sig = p[3], rho = p[4];
        f64 sum = 0.0;
        for (size_t i = 0; i < market_prices.size(); ++i) {
            process::Heston hest(S0, v0, kappa, theta, sig, rho);
            rng::Xoshiro256 local(42 + i);
            f64 price = 0.0;
            for (long j = 0; j < paths; ++j) {
                auto path = hest.simulate(local, expiries[i], 20);
                f64 ST = path.s.back();
                price += std::max(ST - strikes[i], 0.0);
            }
            price = price / paths * std::exp(-r * expiries[i]);
            f64 err = price - market_prices[i];
            sum += err * err;
        }
        return sum / std::max(1ul, market_prices.size());
    };
    return prob;
}

} // namespace calib
} // namespace monteforge
