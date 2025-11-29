#include "monteforge/mlmc.hpp"
#include "monteforge/math_utils.hpp"
#include <vector>
#include <cmath>

namespace monteforge {
namespace analysis {

MLMCResult mlmc_expectation(
    std::function<f64(rng::Rng&, int level)> level_estimator,
    int L,
    long N0,
    rng::Rng& master_rng
) {
    std::vector<f64> means(L+1, 0.0);
    std::vector<f64> vars(L+1, 0.0);
    std::vector<long> Ns(L+1, N0);

    f64 total_cost = 0.0;

    for (int l = 0; l <= L; ++l) {
        long N = Ns[l];
        RealVec samples(N);
        for (long i = 0; i < N; ++i) {
            samples[i] = level_estimator(master_rng, l);
        }
        means[l] = math::mean(samples);
        vars[l] = math::variance(samples);
        total_cost += N * (1 << l); // cost proxy increases with level
    }

    f64 est = 0.0;
    f64 var_est = 0.0;
    for (int l = 0; l <= L; ++l) {
        est += means[l];
        var_est += vars[l] / Ns[l];
    }

    return {est, var_est, total_cost};
}

} // namespace analysis
} // namespace monteforge
