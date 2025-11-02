#include "monteforge/stats.hpp"
#include "monteforge/math_utils.hpp"
#include <algorithm>
#include <cmath>
#include <vector>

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

} // namespace stats
} // namespace monteforge
