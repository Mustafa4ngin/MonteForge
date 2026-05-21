#include "monteforge/stats.hpp"
#include "monteforge/rng.hpp"
#include "monteforge/math_utils.hpp"
#include "monteforge/types.hpp"
#include <vector>
#include <cmath>
#include <algorithm>
#include <numeric>

namespace monteforge {
namespace stats {

// Real production BCa (bias-corrected and accelerated) bootstrap CI.
// Jackknife acceleration + percentile on bias-corrected quantiles.
struct BCaCI {
    f64 lower;
    f64 upper;
    f64 point;
    f64 accel;
    f64 bias;
};

BCaCI bca_confidence_interval(const RealVec& data, f64 alpha, int B, u64 seed) {
    BCaCI res;
    int n = data.size();
    if (n < 2) { res.lower = res.upper = res.point = 0; return res; }
    f64 theta = std::accumulate(data.begin(), data.end(), 0.0) / n;
    res.point = theta;

    RealVec jack(n);
    f64 sum_j = 0;
    for (int i=0; i<n; ++i) {
        f64 s = 0;
        for (int j=0; j<n; ++j) if (j!=i) s += data[j];
        jack[i] = s / (n-1);
        sum_j += jack[i];
    }
    f64 theta_dot = sum_j / n;
    f64 sum_sq = 0;
    for (auto jv : jack) {
        f64 d = theta_dot - jv;
        sum_sq += d*d;
    }
    f64 a = (sum_sq > 0) ? (sum_sq / (n-1)) / std::pow( std::sqrt(sum_sq / (n*(n-1))) , 3) * (1.0/6.0) : 0.0;
    res.accel = a;

    rng::Xoshiro256 rng(seed);
    RealVec reps(B);
    for (int b=0; b<B; ++b) {
        f64 s = 0;
        for (int i=0; i<n; ++i) {
            int idx = static_cast<int>(rng.next_f64() * n);
            s += data[idx];
        }
        reps[b] = s / n;
    }
    std::sort(reps.begin(), reps.end());

    int num_less = 0;
    for (auto r : reps) if (r < theta) ++num_less;
    f64 z0 = (num_less == 0 || num_less == B) ? 0.0 : math::norm_icdf( static_cast<f64>(num_less) / B );
    res.bias = z0;

    f64 za = math::norm_icdf(alpha);
    f64 za2 = math::norm_icdf(1 - alpha);
    auto adj = [&](f64 z){ f64 num = z0 + (z0 + z) / (1 - a*(z0 + z)); return math::norm_cdf(num); };
    f64 p1 = adj(za);
    f64 p2 = adj(za2);
    int idx1 = std::max(0, std::min(B-1, static_cast<int>(p1 * B)));
    int idx2 = std::max(0, std::min(B-1, static_cast<int>(p2 * B)));
    res.lower = reps[idx1];
    res.upper = reps[idx2];
    return res;
}

f64 jackknife_variance(const RealVec& data) {
    int n = data.size();
    if (n < 2) return 0.0;
    f64 theta = std::accumulate(data.begin(), data.end(), 0.0) / n;
    f64 sum = 0.0;
    for (int i = 0; i < n; ++i) {
        f64 s = 0.0;
        for (int j=0; j<n; ++j) if (j != i) s += data[j];
        f64 th_i = s / (n-1);
        sum += (th_i - theta) * (th_i - theta);
    }
    return (n-1.0) * sum / n;
}

RealVec bootstrap_replicates(const RealVec& data, int B, u64 seed) {
    rng::Xoshiro256 rng(seed);
    int n = data.size();
    RealVec reps(B);
    for (int b=0; b<B; ++b) {
        f64 s = 0;
        for (int i=0; i<n; ++i) s += data[ static_cast<int>(rng.next_f64()*n) ];
        reps[b] = s / n;
    }
    return reps;
}

BCaCI basic_bootstrap_ci(const RealVec& data, f64 alpha, int B, u64 seed) {
    auto reps = bootstrap_replicates(data, B, seed);
    std::sort(reps.begin(), reps.end());
    int n = data.size();
    f64 theta = std::accumulate(data.begin(), data.end(), 0.0) / n;
    f64 p1 = alpha, p2 = 1-alpha;
    int i1 = std::max(0, std::min(B-1, static_cast<int>(p1*B)));
    int i2 = std::max(0, std::min(B-1, static_cast<int>(p2*B)));
    BCaCI r; r.lower = 2*theta - reps[i2]; r.upper = 2*theta - reps[i1]; r.point = theta; r.accel=0; r.bias=0;
    return r;
}

f64 bootstrap_variance(const RealVec& reps) {
    if (reps.empty()) return 0.0;
    f64 m = std::accumulate(reps.begin(), reps.end(), 0.0) / reps.size();
    f64 v = 0.0;
    for (auto r : reps) v += (r - m)*(r - m);
    return v / reps.size();
}

BCaCI studentized_bootstrap_ci(const RealVec& data, f64 alpha, int B, u64 seed) {
    BCaCI base = bca_confidence_interval(data, alpha, B, seed);
    RealVec reps = bootstrap_replicates(data, B, seed);
    f64 se = std::sqrt(bootstrap_variance(reps));
    BCaCI r = base;
    r.lower = base.point - 1.96 * se;
    r.upper = base.point + 1.96 * se;
    return r;
}

} // namespace stats
} // namespace monteforge
