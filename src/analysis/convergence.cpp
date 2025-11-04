#include "monteforge/analysis.hpp"
#include "monteforge/math_utils.hpp"
#include <vector>
#include <cmath>

namespace monteforge {
namespace analysis {

f64 convergence_rate(const RealVec& estimates) {
    if (estimates.size() < 4) return 0.0;
    // log-log slope proxy of error vs 1/sqrt(N) not exact here; simple var decay
    f64 v1 = math::variance(RealVec(estimates.begin(), estimates.begin()+estimates.size()/2));
    f64 v2 = math::variance(RealVec(estimates.begin()+estimates.size()/2, estimates.end()));
    if (v2 < 1e-300) return 10.0;
    return 0.5 * std::log(v1 / v2) / std::log(2.0);
}

f64 effective_sample_size(const RealVec& chain) {
    // simple AR(1) approx
    if (chain.size() < 10) return chain.size();
    f64 m = math::mean(chain);
    f64 ac = 0, var = 0;
    for (size_t i=1; i<chain.size(); ++i) {
        f64 d0 = chain[i-1] - m;
        f64 d1 = chain[i] - m;
        ac += d0 * d1;
        var += d0 * d0;
    }
    f64 rho = ac / (var + 1e-300);
    if (rho <= 0) return chain.size();
    return chain.size() * (1 - rho) / (1 + rho);
}

} // namespace analysis
} // namespace monteforge
