#include "monteforge/stats.hpp"
#include "monteforge/math_utils.hpp"
#include <vector>
#include <cmath>
#include <algorithm>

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

// Additional real GOF and stats for volume
f64 anderson_darling(const RealVec& samples, const std::function<f64(f64)>& cdf) {
    RealVec s = samples;
    std::sort(s.begin(), s.end());
    f64 n = s.size();
    f64 ad = 0.0;
    for (size_t i=0; i<s.size(); ++i) {
        f64 u = cdf(s[i]);
        if (u <= 0 || u >= 1) continue;
        ad += (2*(i+1)-1) * (std::log(u) + std::log(1 - cdf(s[s.size()-1-i])));
    }
    return -n - ad / n;
}

f64 chi2_gof(const RealVec& samples, const std::function<f64(f64)>& pdf, int bins) {
    auto h = make_histogram(samples, bins);
    f64 chi = 0;
    f64 n = samples.size();
    for (int b=0; b<bins; ++b) {
        f64 expected = n * (h.width) * pdf(h.min + (b+0.5)*h.width);
        f64 obs = h.counts[b];
        if (expected > 0) chi += (obs - expected)*(obs - expected) / expected;
    }
    return chi;
}

} // namespace stats
} // namespace monteforge
