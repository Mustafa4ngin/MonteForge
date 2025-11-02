#include "monteforge/variance.hpp"
#include "monteforge/math_utils.hpp"
#include <vector>

namespace monteforge {
namespace variance {

ControlVariateResult control_variate(const RealVec& Y, const RealVec& X, f64 known_EX) {
    size_t n = std::min(Y.size(), X.size());
    f64 my = math::mean(RealVec(Y.begin(), Y.begin()+n));
    f64 mx = math::mean(RealVec(X.begin(), X.begin()+n));
    f64 cov = 0, vx = 0;
    for (size_t i=0; i<n; ++i) {
        f64 dy = Y[i] - my;
        f64 dx = X[i] - mx;
        cov += dy * dx;
        vx += dx * dx;
    }
    f64 beta = (vx > 1e-300) ? cov / vx : 0.0;
    f64 est = my - beta * (mx - known_EX);
    f64 var_red = 1.0 - (cov*cov) / ( (vx+1e-12) * (math::variance(RealVec(Y.begin(),Y.begin()+n)) * n + 1e-12) );
    return {est, beta, std::max(0.0, var_red)};
}

f64 stratified_mean(const RealVec& samples, int strata) {
    if (strata <= 1) return math::mean(samples);
    size_t n = samples.size();
    f64 s = 0;
    size_t per = n / strata;
    for (int k=0; k<strata; ++k) {
        size_t lo = k * per;
        size_t hi = std::min(lo + per, n);
        if (hi > lo) s += math::mean(RealVec(samples.begin()+lo, samples.begin()+hi));
    }
    return s / strata;
}

} // namespace variance
} // namespace monteforge
