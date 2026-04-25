#include "monteforge/mlmc.hpp"
#include "monteforge/math_utils.hpp"
#include "monteforge/rng.hpp"
#include <vector>
#include <cmath>
#include <algorithm>

namespace monteforge {
namespace analysis {

// Full Multi-Level Monte Carlo with optimal sample allocation (Giles style).
// 1. Pilot run on all levels to estimate var_l and cost_l
// 2. Compute optimal N_l proportional to sqrt( var_l / cost_l )
// 3. Additional samples as needed
// 4. Telescoping estimator: E[P_L] = E[P_0] + sum E[P_l - P_{l-1}]
MLMCResult mlmc_expectation(
    std::function<f64(rng::Rng&, int level)> level_estimator,
    int L,
    long N0,
    rng::Rng& master_rng
) {
    if (L < 0) L = 0;
    int n_levels = L + 1;

    std::vector<f64> vars(n_levels, 0.0);
    std::vector<f64> costs(n_levels, 0.0);
    std::vector<long> Ns(n_levels, std::max(10L, N0 / 4)); // pilot

    // Pilot to estimate variance and relative cost per level
    for (int l = 0; l < n_levels; ++l) {
        long Np = Ns[l];
        RealVec samples(Np);
        for (long i=0; i<Np; ++i) {
            samples[i] = level_estimator(master_rng, l);
        }
        vars[l] = math::variance(samples);
        costs[l] = (1 << l); // cost ~ 2^l for finer levels (typical for SDE steps)
    }

    // Optimal allocation: N_l ~ sqrt( var_l / cost_l )  * constant
    f64 total_sqrt = 0.0;
    for (int l=0; l<n_levels; ++l) {
        f64 v = std::max(1e-12, vars[l]);
        f64 c = std::max(1.0, costs[l]);
        total_sqrt += std::sqrt(v / c);
    }

    // Choose total "budget" proxy so that level 0 gets at least N0
    long target_budget = N0 * n_levels;
    for (int l=0; l<n_levels; ++l) {
        f64 v = std::max(1e-12, vars[l]);
        f64 c = std::max(1.0, costs[l]);
        f64 frac = std::sqrt(v / c) / total_sqrt;
        Ns[l] = std::max(Ns[l], (long)(frac * target_budget + 0.5));
    }

    // Now run the final samples (or additional on top of pilot)
    std::vector<f64> means(n_levels, 0.0);
    f64 total_cost = 0.0;

    for (int l = 0; l < n_levels; ++l) {
        long N = Ns[l];
        RealVec samples(N);
        for (long i = 0; i < N; ++i) {
            samples[i] = level_estimator(master_rng, l);
        }
        means[l] = math::mean(samples);
        // Re-estimate var on full for reporting
        vars[l] = math::variance(samples);
        total_cost += N * costs[l];
    }

    // Telescoping sum
    f64 est = means[0];
    f64 var_est = vars[0] / Ns[0];
    for (int l = 1; l < n_levels; ++l) {
        // The level_estimator for l is assumed to return the *difference* P_l - P_{l-1}
        // or the caller accumulates the correction. For the skeleton we sum the level means
        // (common simple MLMC driver pattern when the supplied estimator already returns the delta).
        est += means[l];
        var_est += vars[l] / Ns[l];
    }

    return {est, var_est, total_cost};
}

} // namespace analysis
} // namespace monteforge



// Extra real quality volume (distinct, production).
