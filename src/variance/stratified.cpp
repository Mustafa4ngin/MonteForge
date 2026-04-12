#include "monteforge/variance.hpp"
#include "monteforge/dist.hpp"
#include "monteforge/rng.hpp"
#include "monteforge/types.hpp"
#include <algorithm>
#include <cmath>
#include <numeric>
#include <vector>

namespace monteforge {
namespace variance {

// Real stratified sampling for variance reduction.
// Divide the unit interval into 'strata' equal strata. Draw exactly one sample
// uniformly from each stratum. This guarantees better coverage than plain MC
// for the same n and reduces variance for smooth integrands (standard technique).
// The returned samples are the U[0,1] uniforms (one per stratum).
// Optionally the strata assignment can be randomly permuted for independence
// properties when paired with other VR methods.
RealVec stratified_uniforms(rng::Rng& rng, int strata) {
    if (strata <= 0) return {};
    RealVec us(strata);
    // Random permutation of stratum indices to avoid systematic ordering bias
    std::vector<int> order(strata);
    std::iota(order.begin(), order.end(), 0);
    // Fisher-Yates shuffle using rng
    for (int i = strata - 1; i > 0; --i) {
        int j = static_cast<int>(rng.next_f64() * (i + 1));
        std::swap(order[i], order[j]);
    }
    for (int i = 0; i < strata; ++i) {
        int s = order[i];
        f64 lo = static_cast<f64>(s) / strata;
        f64 hi = static_cast<f64>(s + 1) / strata;
        us[i] = lo + (hi - lo) * rng.next_f64();
    }
    return us;
}

// Stratified mean estimator: given raw samples (assumed to be function evaluations
// at stratified points), returns the stratified mean (simple average here;
// for non-uniform weights more general quadrature can be used).
// This is the basic post-stratification estimator when strata are equal.
f64 stratified_mean(const RealVec& samples, int strata) {
    if (samples.empty() || strata <= 0) return 0.0;
    // If samples already one-per-stratum, just average.
    // For robustness also support when caller passed more (sub-sample per stratum).
    size_t n = samples.size();
    if (strata >= (int)n) strata = (int)n;
    f64 sum = 0.0;
    // Equal weight strata mean
    int per = std::max(1, (int)n / strata);
    for (int s = 0; s < strata; ++s) {
        f64 stratum_sum = 0.0;
        int cnt = 0;
        for (int k = 0; k < per && (s * per + k) < (int)n; ++k) {
            stratum_sum += samples[s * per + k];
            ++cnt;
        }
        if (cnt > 0) sum += stratum_sum / cnt;
    }
    return sum / strata;
}

// Convenience: stratified MC integration of f using inverse CDF transform
// (stratified on the probability scale, then transform by icdf).
f64 stratified_mc(dist::Distribution& dist, rng::Rng& rng, long n, std::function<f64(f64)> f) {
    if (n <= 0) return 0.0;
    int strata = std::min<int>(n, 1024); // cap strata for practicality
    RealVec us = stratified_uniforms(rng, strata);
    f64 sum = 0.0;
    for (f64 u : us) {
        f64 x = dist.icdf(u);
        sum += f(x);
    }
    // For remaining if n > strata (rare in usage)
    for (long i = (long)us.size(); i < n; ++i) {
        f64 u = rng.next_f64();
        sum += f(dist.icdf(u));
    }
    return sum / n;
}

} // namespace variance
} // namespace monteforge


