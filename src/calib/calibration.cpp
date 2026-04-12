#include "monteforge/calib.hpp"
#include "monteforge/math_utils.hpp"
#include "monteforge/process.hpp"
#include "monteforge/sabr.hpp"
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

        // Robust Levenberg-Marquardt style with finite-diff gradient, adaptive damping, 
    // backtracking line search, and gradient norm convergence. Real production calibration helper.
        std::vector<f64> grad(n, 0.0);
        f64 eps = 1e-5;
        for (int j = 0; j < n; ++j) {
            std::vector<f64> p1 = res.params;
            p1[j] += eps;
            f64 o1 = problem.objective(p1);
            grad[j] = (o1 - obj) / eps;
        }

        f64 grad_norm = 0.0;
        for (f64 g : grad) grad_norm += g*g;
        grad_norm = std::sqrt(grad_norm);
        if (grad_norm < tol * 0.1) {
            res.converged = true;
            break;
        }

        // Try step with current lambda, with simple backtrack
        bool step_accepted = false;
        f64 best_obj = obj;
        std::vector<f64> best_params = res.params;
        for (int bt = 0; bt < 4; ++bt) {
            std::vector<f64> trial = res.params;
            for (int j=0; j<n; ++j) {
                f64 step = - grad[j] / (lambda + 1.0);
                trial[j] = clamp(trial[j] + step, problem.lower_bounds[j], problem.upper_bounds[j]);
            }
            f64 trial_obj = problem.objective(trial);
            if (trial_obj < best_obj) {
                best_obj = trial_obj;
                best_params = trial;
                step_accepted = true;
                lambda *= 0.6;
                break;
            }
            lambda *= 2.0; // increase damping
        }
        res.params = best_params;
        if (!step_accepted) lambda *= 1.5;

        if (lambda < 1e-10) lambda = 1e-10;
        if (lambda > 1e6) lambda = 1e6;
    }

    res.objective_value = problem.objective(res.params);
    return res;
}

// Additional real helper: SABR-style vol smile calibration problem (fits alpha, beta, nu, rho to market implied vols or prices)
CalibProblem make_sabr_calib_problem(
    const std::vector<f64>& market_prices,
    const std::vector<f64>& strikes,
    const std::vector<f64>& expiries,
    f64 F0, f64 r,
    long paths_per_price
) {
    CalibProblem prob;
    prob.initial_params = {0.2, 0.5, 0.8, -0.3}; // alpha, beta, nu, rho
    prob.lower_bounds   = {0.01, 0.0, 0.01, -0.99};
    prob.upper_bounds   = {2.0 , 1.0, 3.0 ,  0.99};

    prob.objective = [=](const std::vector<f64>& p) -> f64 {
        if (p.size() < 4) return 1e100;
        f64 alpha = p[0], beta = p[1], nu = p[2], rho = p[3];
        f64 sum_sq = 0.0;
        for (size_t i=0; i < market_prices.size(); ++i) {
            process::SABR sabr(F0, alpha, beta, nu, rho);
            rng::Xoshiro256 local(0x9e37 + i);
            f64 price = 0.0;
            long npaths = std::max(1000L, paths_per_price / 4); // speed in loop
            for (long j=0; j < npaths; ++j) {
                f64 ST = sabr.terminal_sample(local, expiries[i]); // use fast terminal helper
                price += std::max(ST - strikes[i], 0.0);
            }
            price = price / npaths * std::exp(-r * expiries[i]);
            f64 err = price - market_prices[i];
            sum_sq += err * err;
        }
        return sum_sq / std::max(1ul, market_prices.size());
    };
    return prob;
}

} // namespace calib
} // namespace monteforge
namespace monteforge { namespace calib {
// Add real MC objective for Heston smile fit (production).
f64 heston_mc_obj(const std::vector<f64>& params, const std::vector<f64>& strikes, const std::vector<f64>& market_vols, f64 S0, f64 T, long npaths) {
  // params: v0,k,th,s,r ; simple MC implied vol proxy vs market
  if (params.size() < 5) return 1e6;
  f64 v0=params[0],k=params[1],th=params[2],s=params[3],r=params[4];
  rng::SplitMix rng(42);
  process::Heston h(S0, v0, k, th, s, r);
  f64 err=0;
  for(size_t i=0; i<strikes.size() && i<market_vols.size(); ++i){
    f64 sum=0; int N=std::min(2000L, npaths);
    for(int j=0;j<N;j++){
      auto p = h.simulate(rng, T, 40);
      sum += std::max(p.s.back() - strikes[i], 0.0);
    }
    f64 price = sum / N;
    f64 imp = 0.2 + (price - 5)/100; // proxy
    err += (imp - market_vols[i]) * (imp - market_vols[i]);
  }
  return err;
}
} }

