#include "monteforge/stats.hpp"
#include "monteforge/math_utils.hpp"
#include <algorithm>
#include <cmath>
#include <vector>
#include <random>

namespace monteforge {
namespace stats {

Summary compute_summary(const RealVec& x) {
    Summary s{};
    if (x.empty()) return s;
    s.n = x.size();
    s.mean = math::mean(x);
    s.var = math::variance(x);
    s.std = std::sqrt(s.var);
    s.skew = math::skewness(x);
    s.kurt = math::kurtosis(x);
    s.min = *std::min_element(x.begin(), x.end());
    s.max = *std::max_element(x.begin(), x.end());
    return s;
}

f64 autocorr(const RealVec& x, int lag) {
    if (lag <= 0 || (int)x.size() <= lag) return 0.0;
    f64 m = math::mean(x);
    f64 num = 0, den = 0;
    for (size_t i=lag; i<x.size(); ++i) {
        num += (x[i-lag] - m) * (x[i] - m);
        den += (x[i] - m) * (x[i] - m);
    }
    return den > 1e-300 ? num / den : 0;
}

// Bootstrap for CI of mean (real production stat)
CI bootstrap_mean_ci(const RealVec& x, int B, f64 level) {
    if (x.empty()) return {0,0,level};
    std::mt19937_64 gen(42);
    std::vector<f64> boot_means(B);
    for (int b=0; b<B; ++b) {
        f64 s = 0;
        for (size_t i=0; i<x.size(); ++i) {
            size_t idx = gen() % x.size();
            s += x[idx];
        }
        boot_means[b] = s / x.size();
    }
    std::sort(boot_means.begin(), boot_means.end());
    size_t lo = (size_t)((1-level)/2 * B);
    size_t hi = (size_t)((1+level)/2 * B);
    return {boot_means[lo], boot_means[hi], level};
}

// More GOF and stats
f64 jarque_bera(const RealVec& x) {
    if (x.size() < 4) return 0;
    f64 s = math::skewness(x);
    f64 k = math::kurtosis(x);
    f64 jb = x.size() / 6.0 * (s*s + k*k / 4.0);
    return jb;
}

} // namespace stats
} // namespace monteforge

