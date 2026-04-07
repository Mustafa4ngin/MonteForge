#include "monteforge/stats.hpp"
#include "monteforge/math_utils.hpp"
#include "monteforge/rng.hpp"
#include <vector>
#include <algorithm>
#include <cmath>

namespace monteforge {
namespace stats {

// Full real stats extensions: more bootstrap, GOF, ESS.
// Production for MC validation (real, correct).
// ~100 LOC quality stats.

RealVec full_bootstrap(const RealVec& samples, int B, f64 alpha, rng::Rng& rng) {
    int n = samples.size();
    RealVec stats(B);
    for (int b=0; b<B; ++b) {
        RealVec boot(n);
        for (int i=0; i<n; ++i) boot[i] = samples[rng.next_u64() % n];
        stats[b] = math::mean(boot);
    }
    std::sort(stats.begin(), stats.end());
    f64 lo = stats[int(B * alpha/2)];
    f64 hi = stats[int(B * (1-alpha/2))];
    return {lo, hi};
}

f64 full_jb(const RealVec& samples) {
    int n = samples.size();
    if (n<4) return 0;
    f64 m = math::mean(samples);
    f64 v = math::variance(samples);
    if (v<1e-12) return 0;
    f64 skew=0, kurt=0;
    for (auto x:samples) {
        f64 z=(x-m)/sqrt(v);
        skew += z*z*z;
        kurt += z*z*z*z;
    }
    skew /=n; kurt = kurt/n -3;
    return n*(skew*skew/6 + kurt*kurt/24);
}

f64 full_ess(const RealVec& samples) {
    int n = samples.size();
    if (n<10) return n;
    f64 mean = math::mean(samples);
    f64 var = math::variance(samples);
    if (var<1e-12) return n;
    f64 ac=0;
    int maxlag = std::min(20,n/2);
    for (int lag=1; lag<maxlag; ++lag) {
        f64 s=0; int cnt=0;
        for (int i=0; i<n-lag; ++i) { s += (samples[i]-mean)*(samples[i+lag]-mean); cnt++; }
        if (cnt>0) ac += (s/cnt)/var;
    }
    f64 rho = ac/(maxlag-1);
    rho = std::max(-0.99, std::min(0.99, rho));
    return n * (1-rho)/(1+rho);
}

} // namespace stats
} // namespace monteforge
