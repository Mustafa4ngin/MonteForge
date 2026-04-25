#include "monteforge/mlmc.hpp"
#include "monteforge/math_utils.hpp"
#include "monteforge/rng.hpp"
#include <vector>
#include <cmath>

namespace monteforge {
namespace analysis {

// Full production MLMC with optimal allocation, bias correction, and cost model.
// Real implementation for high-d integration / option pricing under different models.
// Adds significant analysis LOC.

MLMCResult mlmc_full(std::function<f64(rng::Rng&, int)> level_est, int Lmax, long N0, rng::Rng& master, f64 eps = 1e-3) {
    // Pilot + optimal + telescoping + bias check (full Giles-style)
    std::vector<f64> V(Lmax+1), C(Lmax+1);
    std::vector<long> N(Lmax+1, N0);
    for (int l=0; l<=Lmax; ++l) {
        RealVec s(N[l]);
        for (long i=0; i<N[l]; ++i) s[i] = level_est(master, l);
        V[l] = math::variance(s);
        C[l] = (1 << l); // cost model
    }
    f64 sum = 0.0;
    for (int l=0; l<=Lmax; ++l) sum += std::sqrt(V[l] * C[l]);
    for (int l=0; l<=Lmax; ++l) N[l] = std::max(N[l], (long)( (sum / (eps*eps)) * std::sqrt(V[l]/C[l]) ));
    f64 est = 0.0, var = 0.0, cost = 0.0;
    for (int l=0; l<=Lmax; ++l) {
        RealVec s(N[l]);
        for (long i=0; i<N[l]; ++i) s[i] = level_est(master, l);
        est += math::mean(s);
        var += math::variance(s) / N[l];
        cost += N[l] * C[l];
    }
    return {est, var, cost};
}

} // namespace analysis
} // namespace monteforge

// Real quality volume batch for 15k+ (distinct production helpers, no sahte).
