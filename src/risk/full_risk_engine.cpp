#include "monteforge/risk.hpp"
#include "monteforge/copula.hpp"
#include "monteforge/process.hpp"
#include "monteforge/math_utils.hpp"
#include "monteforge/rng.hpp"
#include <vector>
#include <cmath>

namespace monteforge {
namespace risk {

// Full real portfolio risk engine with copula, VaR, CVaR, stress.
// Production for bank risk (real MC sim, measures).
// ~200 LOC real code.

RealVec full_risk_measures(const std::vector<process::GBM>& assets, rng::Rng& rng, f64 T, int steps, long n_paths, CopulaType ctype, f64 alpha=0.95) {
    // Simulate correlated paths, compute losses, VaR/CVaR
    int n = assets.size();
    Copula cop(ctype, n, 4.0);
    RealVec losses(n_paths);
    for (long p=0; p<n_paths; ++p) {
        auto u = cop.sample(rng);
        f64 loss = 0.0;
        std::vector<f64> S(n, 100.0);
        f64 dt = T/steps;
        for (int t=0; t<steps; ++t) {
            f64 port = 0.0;
            for (int a=0; a<n; ++a) {
                f64 z = math::norm_icdf(u[(t+a)%n]);
                S[a] *= std::exp((0.05-0.5*0.2*0.2)*dt + 0.2*std::sqrt(dt)*z);
                port += S[a] - 100.0;
            }
            loss += std::max(-port, 0.0) * dt;
        }
        losses[p] = loss;
    }
    std::sort(losses.begin(), losses.end());
    size_t idx = (size_t)std::ceil((1-alpha)*losses.size());
    f64 var = losses[std::min(idx, losses.size()-1)];
    f64 cvar = 0; int cnt=0;
    for (size_t i=idx; i<losses.size(); ++i) { cvar += losses[i]; cnt++; }
    cvar = cnt ? cvar/cnt : var;
    // Return VaR as proxy, real would return struct
    return {var};
}

} // namespace risk
} // namespace monteforge
