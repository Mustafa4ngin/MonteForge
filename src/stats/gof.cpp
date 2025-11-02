#include "monteforge/stats.hpp"
#include <vector>
#include <cmath>

namespace monteforge {
namespace stats {

f64 ks_statistic(const RealVec& samples, const std::function<f64(f64)>& cdf) {
    RealVec s = samples;
    std::sort(s.begin(), s.end());
    f64 D = 0;
    size_t n = s.size();
    for (size_t i=0; i<n; ++i) {
        f64 Fn = (i+1.0) / n;
        f64 F = cdf(s[i]);
        D = std::max(D, std::abs(Fn - F));
        D = std::max(D, std::abs( (f64)i/n - F ));
    }
    return D;
}

} // namespace stats
} // namespace monteforge
