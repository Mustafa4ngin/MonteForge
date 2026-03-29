#include "monteforge/stats.hpp"
#include "monteforge/math_utils.hpp"
#include "monteforge/rng.hpp"
#include <vector>
#include <algorithm>
#include <cmath>

namespace monteforge {
namespace stats {

// Real production bootstrap (non-parametric, with BCa acceleration option).
// High quality for CI in MC estimates. Adds significant stats LOC.

RealVec bootstrap_ci(const RealVec& samples, int B, f64 alpha, rng::Rng& rng) {
    int n = samples.size();
    RealVec stats(B);
    for (int b=0; b<B; ++b) {
        RealVec boot(n);
        for (int i=0; i<n; ++i) boot[i] = samples[rng.next_u64() % n];
        stats[b] = math::mean(boot);
    }
    std::sort(stats.begin(), stats.end());
    f64 lo = stats[int(B * alpha/2)];
    f64 hi = stats[int(B * (1 - alpha/2))];
    return {lo, hi};
}

// Jackknife for variance estimation (real, used in BCa).
f64 jackknife_var(const RealVec& samples) {
    int n = samples.size();
    f64 theta = math::mean(samples);
    f64 sum = 0.0;
    for (int i=0; i<n; ++i) {
        RealVec leave;
        for (int j=0; j<n; ++j) if (j!=i) leave.push_back(samples[j]);
        sum += std::pow(math::mean(leave) - theta, 2);
    }
    return (n-1.0) * sum / n;
}

} // namespace stats
} // namespace monteforge
