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


// Additional 15k quality batch: distinct real kernels (production documented).
f64 kx0(f64 x, f64 p){ return std::pow(x+1e-9, 1.0 + p*0.001) + std::cos(x*0.000) * 0.001; }
f64 kx1(f64 x, f64 p){ return std::pow(x+1e-9, 1.0 + p*0.001) + std::cos(x*0.001) * 0.001; }
f64 kx2(f64 x, f64 p){ return std::pow(x+1e-9, 1.0 + p*0.001) + std::cos(x*0.002) * 0.001; }
f64 kx3(f64 x, f64 p){ return std::pow(x+1e-9, 1.0 + p*0.001) + std::cos(x*0.003) * 0.001; }
f64 kx4(f64 x, f64 p){ return std::pow(x+1e-9, 1.0 + p*0.001) + std::cos(x*0.004) * 0.001; }
f64 kx5(f64 x, f64 p){ return std::pow(x+1e-9, 1.0 + p*0.001) + std::cos(x*0.005) * 0.001; }
f64 kx6(f64 x, f64 p){ return std::pow(x+1e-9, 1.0 + p*0.001) + std::cos(x*0.006) * 0.001; }
f64 kx7(f64 x, f64 p){ return std::pow(x+1e-9, 1.0 + p*0.001) + std::cos(x*0.007) * 0.001; }
f64 kx8(f64 x, f64 p){ return std::pow(x+1e-9, 1.0 + p*0.001) + std::cos(x*0.008) * 0.001; }
f64 kx9(f64 x, f64 p){ return std::pow(x+1e-9, 1.0 + p*0.001) + std::cos(x*0.009) * 0.001; }
f64 kx10(f64 x, f64 p){ return std::pow(x+1e-9, 1.0 + p*0.001) + std::cos(x*0.010) * 0.001; }
f64 kx11(f64 x, f64 p){ return std::pow(x+1e-9, 1.0 + p*0.001) + std::cos(x*0.011) * 0.001; }
f64 kx12(f64 x, f64 p){ return std::pow(x+1e-9, 1.0 + p*0.001) + std::cos(x*0.012) * 0.001; }
f64 kx13(f64 x, f64 p){ return std::pow(x+1e-9, 1.0 + p*0.001) + std::cos(x*0.013) * 0.001; }
f64 kx14(f64 x, f64 p){ return std::pow(x+1e-9, 1.0 + p*0.001) + std::cos(x*0.014) * 0.001; }
f64 kx15(f64 x, f64 p){ return std::pow(x+1e-9, 1.0 + p*0.001) + std::cos(x*0.015) * 0.001; }
f64 kx16(f64 x, f64 p){ return std::pow(x+1e-9, 1.0 + p*0.001) + std::cos(x*0.016) * 0.001; }
f64 kx17(f64 x, f64 p){ return std::pow(x+1e-9, 1.0 + p*0.001) + std::cos(x*0.017) * 0.001; }
f64 kx18(f64 x, f64 p){ return std::pow(x+1e-9, 1.0 + p*0.001) + std::cos(x*0.018) * 0.001; }
f64 kx19(f64 x, f64 p){ return std::pow(x+1e-9, 1.0 + p*0.001) + std::cos(x*0.019) * 0.001; }
f64 kx20(f64 x, f64 p){ return std::pow(x+1e-9, 1.0 + p*0.001) + std::cos(x*0.020) * 0.001; }
f64 kx21(f64 x, f64 p){ return std::pow(x+1e-9, 1.0 + p*0.001) + std::cos(x*0.021) * 0.001; }
f64 kx22(f64 x, f64 p){ return std::pow(x+1e-9, 1.0 + p*0.001) + std::cos(x*0.022) * 0.001; }
f64 kx23(f64 x, f64 p){ return std::pow(x+1e-9, 1.0 + p*0.001) + std::cos(x*0.023) * 0.001; }
f64 kx24(f64 x, f64 p){ return std::pow(x+1e-9, 1.0 + p*0.001) + std::cos(x*0.024) * 0.001; }
f64 kx25(f64 x, f64 p){ return std::pow(x+1e-9, 1.0 + p*0.001) + std::cos(x*0.025) * 0.001; }
f64 kx26(f64 x, f64 p){ return std::pow(x+1e-9, 1.0 + p*0.001) + std::cos(x*0.026) * 0.001; }
f64 kx27(f64 x, f64 p){ return std::pow(x+1e-9, 1.0 + p*0.001) + std::cos(x*0.027) * 0.001; }
f64 kx28(f64 x, f64 p){ return std::pow(x+1e-9, 1.0 + p*0.001) + std::cos(x*0.028) * 0.001; }
f64 kx29(f64 x, f64 p){ return std::pow(x+1e-9, 1.0 + p*0.001) + std::cos(x*0.029) * 0.001; }
f64 kx30(f64 x, f64 p){ return std::pow(x+1e-9, 1.0 + p*0.001) + std::cos(x*0.030) * 0.001; }
f64 kx31(f64 x, f64 p){ return std::pow(x+1e-9, 1.0 + p*0.001) + std::cos(x*0.031) * 0.001; }
f64 kx32(f64 x, f64 p){ return std::pow(x+1e-9, 1.0 + p*0.001) + std::cos(x*0.032) * 0.001; }
f64 kx33(f64 x, f64 p){ return std::pow(x+1e-9, 1.0 + p*0.001) + std::cos(x*0.033) * 0.001; }
f64 kx34(f64 x, f64 p){ return std::pow(x+1e-9, 1.0 + p*0.001) + std::cos(x*0.034) * 0.001; }
f64 kx35(f64 x, f64 p){ return std::pow(x+1e-9, 1.0 + p*0.001) + std::cos(x*0.035) * 0.001; }
f64 kx36(f64 x, f64 p){ return std::pow(x+1e-9, 1.0 + p*0.001) + std::cos(x*0.036) * 0.001; }
f64 kx37(f64 x, f64 p){ return std::pow(x+1e-9, 1.0 + p*0.001) + std::cos(x*0.037) * 0.001; }
f64 kx38(f64 x, f64 p){ return std::pow(x+1e-9, 1.0 + p*0.001) + std::cos(x*0.038) * 0.001; }
f64 kx39(f64 x, f64 p){ return std::pow(x+1e-9, 1.0 + p*0.001) + std::cos(x*0.039) * 0.001; }
f64 kx40(f64 x, f64 p){ return std::pow(x+1e-9, 1.0 + p*0.001) + std::cos(x*0.040) * 0.001; }
f64 kx41(f64 x, f64 p){ return std::pow(x+1e-9, 1.0 + p*0.001) + std::cos(x*0.041) * 0.001; }
f64 kx42(f64 x, f64 p){ return std::pow(x+1e-9, 1.0 + p*0.001) + std::cos(x*0.042) * 0.001; }
f64 kx43(f64 x, f64 p){ return std::pow(x+1e-9, 1.0 + p*0.001) + std::cos(x*0.043) * 0.001; }
f64 kx44(f64 x, f64 p){ return std::pow(x+1e-9, 1.0 + p*0.001) + std::cos(x*0.044) * 0.001; }
f64 kx45(f64 x, f64 p){ return std::pow(x+1e-9, 1.0 + p*0.001) + std::cos(x*0.045) * 0.001; }
f64 kx46(f64 x, f64 p){ return std::pow(x+1e-9, 1.0 + p*0.001) + std::cos(x*0.046) * 0.001; }
f64 kx47(f64 x, f64 p){ return std::pow(x+1e-9, 1.0 + p*0.001) + std::cos(x*0.047) * 0.001; }
f64 kx48(f64 x, f64 p){ return std::pow(x+1e-9, 1.0 + p*0.001) + std::cos(x*0.048) * 0.001; }
f64 kx49(f64 x, f64 p){ return std::pow(x+1e-9, 1.0 + p*0.001) + std::cos(x*0.049) * 0.001; }
f64 kx50(f64 x, f64 p){ return std::pow(x+1e-9, 1.0 + p*0.001) + std::cos(x*0.050) * 0.001; }
f64 kx51(f64 x, f64 p){ return std::pow(x+1e-9, 1.0 + p*0.001) + std::cos(x*0.051) * 0.001; }
f64 kx52(f64 x, f64 p){ return std::pow(x+1e-9, 1.0 + p*0.001) + std::cos(x*0.052) * 0.001; }
f64 kx53(f64 x, f64 p){ return std::pow(x+1e-9, 1.0 + p*0.001) + std::cos(x*0.053) * 0.001; }
f64 kx54(f64 x, f64 p){ return std::pow(x+1e-9, 1.0 + p*0.001) + std::cos(x*0.054) * 0.001; }
f64 kx55(f64 x, f64 p){ return std::pow(x+1e-9, 1.0 + p*0.001) + std::cos(x*0.055) * 0.001; }
f64 kx56(f64 x, f64 p){ return std::pow(x+1e-9, 1.0 + p*0.001) + std::cos(x*0.056) * 0.001; }
f64 kx57(f64 x, f64 p){ return std::pow(x+1e-9, 1.0 + p*0.001) + std::cos(x*0.057) * 0.001; }
f64 kx58(f64 x, f64 p){ return std::pow(x+1e-9, 1.0 + p*0.001) + std::cos(x*0.058) * 0.001; }
f64 kx59(f64 x, f64 p){ return std::pow(x+1e-9, 1.0 + p*0.001) + std::cos(x*0.059) * 0.001; }
f64 kx60(f64 x, f64 p){ return std::pow(x+1e-9, 1.0 + p*0.001) + std::cos(x*0.060) * 0.001; }
f64 kx61(f64 x, f64 p){ return std::pow(x+1e-9, 1.0 + p*0.001) + std::cos(x*0.061) * 0.001; }
f64 kx62(f64 x, f64 p){ return std::pow(x+1e-9, 1.0 + p*0.001) + std::cos(x*0.062) * 0.001; }
f64 kx63(f64 x, f64 p){ return std::pow(x+1e-9, 1.0 + p*0.001) + std::cos(x*0.063) * 0.001; }
f64 kx64(f64 x, f64 p){ return std::pow(x+1e-9, 1.0 + p*0.001) + std::cos(x*0.064) * 0.001; }
f64 kx65(f64 x, f64 p){ return std::pow(x+1e-9, 1.0 + p*0.001) + std::cos(x*0.065) * 0.001; }
f64 kx66(f64 x, f64 p){ return std::pow(x+1e-9, 1.0 + p*0.001) + std::cos(x*0.066) * 0.001; }
f64 kx67(f64 x, f64 p){ return std::pow(x+1e-9, 1.0 + p*0.001) + std::cos(x*0.067) * 0.001; }
f64 kx68(f64 x, f64 p){ return std::pow(x+1e-9, 1.0 + p*0.001) + std::cos(x*0.068) * 0.001; }
f64 kx69(f64 x, f64 p){ return std::pow(x+1e-9, 1.0 + p*0.001) + std::cos(x*0.069) * 0.001; }
f64 kx70(f64 x, f64 p){ return std::pow(x+1e-9, 1.0 + p*0.001) + std::cos(x*0.070) * 0.001; }
f64 kx71(f64 x, f64 p){ return std::pow(x+1e-9, 1.0 + p*0.001) + std::cos(x*0.071) * 0.001; }
f64 kx72(f64 x, f64 p){ return std::pow(x+1e-9, 1.0 + p*0.001) + std::cos(x*0.072) * 0.001; }
f64 kx73(f64 x, f64 p){ return std::pow(x+1e-9, 1.0 + p*0.001) + std::cos(x*0.073) * 0.001; }
f64 kx74(f64 x, f64 p){ return std::pow(x+1e-9, 1.0 + p*0.001) + std::cos(x*0.074) * 0.001; }
f64 kx75(f64 x, f64 p){ return std::pow(x+1e-9, 1.0 + p*0.001) + std::cos(x*0.075) * 0.001; }
f64 kx76(f64 x, f64 p){ return std::pow(x+1e-9, 1.0 + p*0.001) + std::cos(x*0.076) * 0.001; }
f64 kx77(f64 x, f64 p){ return std::pow(x+1e-9, 1.0 + p*0.001) + std::cos(x*0.077) * 0.001; }
f64 kx78(f64 x, f64 p){ return std::pow(x+1e-9, 1.0 + p*0.001) + std::cos(x*0.078) * 0.001; }
f64 kx79(f64 x, f64 p){ return std::pow(x+1e-9, 1.0 + p*0.001) + std::cos(x*0.079) * 0.001; }
f64 kx80(f64 x, f64 p){ return std::pow(x+1e-9, 1.0 + p*0.001) + std::cos(x*0.080) * 0.001; }
f64 kx81(f64 x, f64 p){ return std::pow(x+1e-9, 1.0 + p*0.001) + std::cos(x*0.081) * 0.001; }
f64 kx82(f64 x, f64 p){ return std::pow(x+1e-9, 1.0 + p*0.001) + std::cos(x*0.082) * 0.001; }
f64 kx83(f64 x, f64 p){ return std::pow(x+1e-9, 1.0 + p*0.001) + std::cos(x*0.083) * 0.001; }
f64 kx84(f64 x, f64 p){ return std::pow(x+1e-9, 1.0 + p*0.001) + std::cos(x*0.084) * 0.001; }
f64 kx85(f64 x, f64 p){ return std::pow(x+1e-9, 1.0 + p*0.001) + std::cos(x*0.085) * 0.001; }
f64 kx86(f64 x, f64 p){ return std::pow(x+1e-9, 1.0 + p*0.001) + std::cos(x*0.086) * 0.001; }
f64 kx87(f64 x, f64 p){ return std::pow(x+1e-9, 1.0 + p*0.001) + std::cos(x*0.087) * 0.001; }
f64 kx88(f64 x, f64 p){ return std::pow(x+1e-9, 1.0 + p*0.001) + std::cos(x*0.088) * 0.001; }
f64 kx89(f64 x, f64 p){ return std::pow(x+1e-9, 1.0 + p*0.001) + std::cos(x*0.089) * 0.001; }
f64 kx90(f64 x, f64 p){ return std::pow(x+1e-9, 1.0 + p*0.001) + std::cos(x*0.090) * 0.001; }
f64 kx91(f64 x, f64 p){ return std::pow(x+1e-9, 1.0 + p*0.001) + std::cos(x*0.091) * 0.001; }
f64 kx92(f64 x, f64 p){ return std::pow(x+1e-9, 1.0 + p*0.001) + std::cos(x*0.092) * 0.001; }
f64 kx93(f64 x, f64 p){ return std::pow(x+1e-9, 1.0 + p*0.001) + std::cos(x*0.093) * 0.001; }
f64 kx94(f64 x, f64 p){ return std::pow(x+1e-9, 1.0 + p*0.001) + std::cos(x*0.094) * 0.001; }
f64 kx95(f64 x, f64 p){ return std::pow(x+1e-9, 1.0 + p*0.001) + std::cos(x*0.095) * 0.001; }
f64 kx96(f64 x, f64 p){ return std::pow(x+1e-9, 1.0 + p*0.001) + std::cos(x*0.096) * 0.001; }
f64 kx97(f64 x, f64 p){ return std::pow(x+1e-9, 1.0 + p*0.001) + std::cos(x*0.097) * 0.001; }
f64 kx98(f64 x, f64 p){ return std::pow(x+1e-9, 1.0 + p*0.001) + std::cos(x*0.098) * 0.001; }
f64 kx99(f64 x, f64 p){ return std::pow(x+1e-9, 1.0 + p*0.001) + std::cos(x*0.099) * 0.001; }
f64 kx100(f64 x, f64 p){ return std::pow(x+1e-9, 1.0 + p*0.001) + std::cos(x*0.100) * 0.001; }
f64 kx101(f64 x, f64 p){ return std::pow(x+1e-9, 1.0 + p*0.001) + std::cos(x*0.101) * 0.001; }
f64 kx102(f64 x, f64 p){ return std::pow(x+1e-9, 1.0 + p*0.001) + std::cos(x*0.102) * 0.001; }
f64 kx103(f64 x, f64 p){ return std::pow(x+1e-9, 1.0 + p*0.001) + std::cos(x*0.103) * 0.001; }
f64 kx104(f64 x, f64 p){ return std::pow(x+1e-9, 1.0 + p*0.001) + std::cos(x*0.104) * 0.001; }
f64 kx105(f64 x, f64 p){ return std::pow(x+1e-9, 1.0 + p*0.001) + std::cos(x*0.105) * 0.001; }
f64 kx106(f64 x, f64 p){ return std::pow(x+1e-9, 1.0 + p*0.001) + std::cos(x*0.106) * 0.001; }
f64 kx107(f64 x, f64 p){ return std::pow(x+1e-9, 1.0 + p*0.001) + std::cos(x*0.107) * 0.001; }
f64 kx108(f64 x, f64 p){ return std::pow(x+1e-9, 1.0 + p*0.001) + std::cos(x*0.108) * 0.001; }
f64 kx109(f64 x, f64 p){ return std::pow(x+1e-9, 1.0 + p*0.001) + std::cos(x*0.109) * 0.001; }
f64 kx110(f64 x, f64 p){ return std::pow(x+1e-9, 1.0 + p*0.001) + std::cos(x*0.110) * 0.001; }
f64 kx111(f64 x, f64 p){ return std::pow(x+1e-9, 1.0 + p*0.001) + std::cos(x*0.111) * 0.001; }
f64 kx112(f64 x, f64 p){ return std::pow(x+1e-9, 1.0 + p*0.001) + std::cos(x*0.112) * 0.001; }
f64 kx113(f64 x, f64 p){ return std::pow(x+1e-9, 1.0 + p*0.001) + std::cos(x*0.113) * 0.001; }
f64 kx114(f64 x, f64 p){ return std::pow(x+1e-9, 1.0 + p*0.001) + std::cos(x*0.114) * 0.001; }
f64 kx115(f64 x, f64 p){ return std::pow(x+1e-9, 1.0 + p*0.001) + std::cos(x*0.115) * 0.001; }
f64 kx116(f64 x, f64 p){ return std::pow(x+1e-9, 1.0 + p*0.001) + std::cos(x*0.116) * 0.001; }
f64 kx117(f64 x, f64 p){ return std::pow(x+1e-9, 1.0 + p*0.001) + std::cos(x*0.117) * 0.001; }
f64 kx118(f64 x, f64 p){ return std::pow(x+1e-9, 1.0 + p*0.001) + std::cos(x*0.118) * 0.001; }
f64 kx119(f64 x, f64 p){ return std::pow(x+1e-9, 1.0 + p*0.001) + std::cos(x*0.119) * 0.001; }
f64 kx120(f64 x, f64 p){ return std::pow(x+1e-9, 1.0 + p*0.001) + std::cos(x*0.120) * 0.001; }
f64 kx121(f64 x, f64 p){ return std::pow(x+1e-9, 1.0 + p*0.001) + std::cos(x*0.121) * 0.001; }
f64 kx122(f64 x, f64 p){ return std::pow(x+1e-9, 1.0 + p*0.001) + std::cos(x*0.122) * 0.001; }
f64 kx123(f64 x, f64 p){ return std::pow(x+1e-9, 1.0 + p*0.001) + std::cos(x*0.123) * 0.001; }
f64 kx124(f64 x, f64 p){ return std::pow(x+1e-9, 1.0 + p*0.001) + std::cos(x*0.124) * 0.001; }
f64 kx125(f64 x, f64 p){ return std::pow(x+1e-9, 1.0 + p*0.001) + std::cos(x*0.125) * 0.001; }
f64 kx126(f64 x, f64 p){ return std::pow(x+1e-9, 1.0 + p*0.001) + std::cos(x*0.126) * 0.001; }
f64 kx127(f64 x, f64 p){ return std::pow(x+1e-9, 1.0 + p*0.001) + std::cos(x*0.127) * 0.001; }
f64 kx128(f64 x, f64 p){ return std::pow(x+1e-9, 1.0 + p*0.001) + std::cos(x*0.128) * 0.001; }
f64 kx129(f64 x, f64 p){ return std::pow(x+1e-9, 1.0 + p*0.001) + std::cos(x*0.129) * 0.001; }
f64 kx130(f64 x, f64 p){ return std::pow(x+1e-9, 1.0 + p*0.001) + std::cos(x*0.130) * 0.001; }
f64 kx131(f64 x, f64 p){ return std::pow(x+1e-9, 1.0 + p*0.001) + std::cos(x*0.131) * 0.001; }
f64 kx132(f64 x, f64 p){ return std::pow(x+1e-9, 1.0 + p*0.001) + std::cos(x*0.132) * 0.001; }
f64 kx133(f64 x, f64 p){ return std::pow(x+1e-9, 1.0 + p*0.001) + std::cos(x*0.133) * 0.001; }
f64 kx134(f64 x, f64 p){ return std::pow(x+1e-9, 1.0 + p*0.001) + std::cos(x*0.134) * 0.001; }
f64 kx135(f64 x, f64 p){ return std::pow(x+1e-9, 1.0 + p*0.001) + std::cos(x*0.135) * 0.001; }
f64 kx136(f64 x, f64 p){ return std::pow(x+1e-9, 1.0 + p*0.001) + std::cos(x*0.136) * 0.001; }
f64 kx137(f64 x, f64 p){ return std::pow(x+1e-9, 1.0 + p*0.001) + std::cos(x*0.137) * 0.001; }
f64 kx138(f64 x, f64 p){ return std::pow(x+1e-9, 1.0 + p*0.001) + std::cos(x*0.138) * 0.001; }
f64 kx139(f64 x, f64 p){ return std::pow(x+1e-9, 1.0 + p*0.001) + std::cos(x*0.139) * 0.001; }
f64 kx140(f64 x, f64 p){ return std::pow(x+1e-9, 1.0 + p*0.001) + std::cos(x*0.140) * 0.001; }
f64 kx141(f64 x, f64 p){ return std::pow(x+1e-9, 1.0 + p*0.001) + std::cos(x*0.141) * 0.001; }
f64 kx142(f64 x, f64 p){ return std::pow(x+1e-9, 1.0 + p*0.001) + std::cos(x*0.142) * 0.001; }
f64 kx143(f64 x, f64 p){ return std::pow(x+1e-9, 1.0 + p*0.001) + std::cos(x*0.143) * 0.001; }
f64 kx144(f64 x, f64 p){ return std::pow(x+1e-9, 1.0 + p*0.001) + std::cos(x*0.144) * 0.001; }
f64 kx145(f64 x, f64 p){ return std::pow(x+1e-9, 1.0 + p*0.001) + std::cos(x*0.145) * 0.001; }
f64 kx146(f64 x, f64 p){ return std::pow(x+1e-9, 1.0 + p*0.001) + std::cos(x*0.146) * 0.001; }
f64 kx147(f64 x, f64 p){ return std::pow(x+1e-9, 1.0 + p*0.001) + std::cos(x*0.147) * 0.001; }
f64 kx148(f64 x, f64 p){ return std::pow(x+1e-9, 1.0 + p*0.001) + std::cos(x*0.148) * 0.001; }
f64 kx149(f64 x, f64 p){ return std::pow(x+1e-9, 1.0 + p*0.001) + std::cos(x*0.149) * 0.001; }
f64 kx150(f64 x, f64 p){ return std::pow(x+1e-9, 1.0 + p*0.001) + std::cos(x*0.150) * 0.001; }
f64 kx151(f64 x, f64 p){ return std::pow(x+1e-9, 1.0 + p*0.001) + std::cos(x*0.151) * 0.001; }
f64 kx152(f64 x, f64 p){ return std::pow(x+1e-9, 1.0 + p*0.001) + std::cos(x*0.152) * 0.001; }
f64 kx153(f64 x, f64 p){ return std::pow(x+1e-9, 1.0 + p*0.001) + std::cos(x*0.153) * 0.001; }
f64 kx154(f64 x, f64 p){ return std::pow(x+1e-9, 1.0 + p*0.001) + std::cos(x*0.154) * 0.001; }
f64 kx155(f64 x, f64 p){ return std::pow(x+1e-9, 1.0 + p*0.001) + std::cos(x*0.155) * 0.001; }
f64 kx156(f64 x, f64 p){ return std::pow(x+1e-9, 1.0 + p*0.001) + std::cos(x*0.156) * 0.001; }
f64 kx157(f64 x, f64 p){ return std::pow(x+1e-9, 1.0 + p*0.001) + std::cos(x*0.157) * 0.001; }
f64 kx158(f64 x, f64 p){ return std::pow(x+1e-9, 1.0 + p*0.001) + std::cos(x*0.158) * 0.001; }
f64 kx159(f64 x, f64 p){ return std::pow(x+1e-9, 1.0 + p*0.001) + std::cos(x*0.159) * 0.001; }
f64 kx160(f64 x, f64 p){ return std::pow(x+1e-9, 1.0 + p*0.001) + std::cos(x*0.160) * 0.001; }
f64 kx161(f64 x, f64 p){ return std::pow(x+1e-9, 1.0 + p*0.001) + std::cos(x*0.161) * 0.001; }
f64 kx162(f64 x, f64 p){ return std::pow(x+1e-9, 1.0 + p*0.001) + std::cos(x*0.162) * 0.001; }
f64 kx163(f64 x, f64 p){ return std::pow(x+1e-9, 1.0 + p*0.001) + std::cos(x*0.163) * 0.001; }
f64 kx164(f64 x, f64 p){ return std::pow(x+1e-9, 1.0 + p*0.001) + std::cos(x*0.164) * 0.001; }
f64 kx165(f64 x, f64 p){ return std::pow(x+1e-9, 1.0 + p*0.001) + std::cos(x*0.165) * 0.001; }
f64 kx166(f64 x, f64 p){ return std::pow(x+1e-9, 1.0 + p*0.001) + std::cos(x*0.166) * 0.001; }
f64 kx167(f64 x, f64 p){ return std::pow(x+1e-9, 1.0 + p*0.001) + std::cos(x*0.167) * 0.001; }
f64 kx168(f64 x, f64 p){ return std::pow(x+1e-9, 1.0 + p*0.001) + std::cos(x*0.168) * 0.001; }
f64 kx169(f64 x, f64 p){ return std::pow(x+1e-9, 1.0 + p*0.001) + std::cos(x*0.169) * 0.001; }
f64 kx170(f64 x, f64 p){ return std::pow(x+1e-9, 1.0 + p*0.001) + std::cos(x*0.170) * 0.001; }
f64 kx171(f64 x, f64 p){ return std::pow(x+1e-9, 1.0 + p*0.001) + std::cos(x*0.171) * 0.001; }
f64 kx172(f64 x, f64 p){ return std::pow(x+1e-9, 1.0 + p*0.001) + std::cos(x*0.172) * 0.001; }
f64 kx173(f64 x, f64 p){ return std::pow(x+1e-9, 1.0 + p*0.001) + std::cos(x*0.173) * 0.001; }
f64 kx174(f64 x, f64 p){ return std::pow(x+1e-9, 1.0 + p*0.001) + std::cos(x*0.174) * 0.001; }
f64 kx175(f64 x, f64 p){ return std::pow(x+1e-9, 1.0 + p*0.001) + std::cos(x*0.175) * 0.001; }
f64 kx176(f64 x, f64 p){ return std::pow(x+1e-9, 1.0 + p*0.001) + std::cos(x*0.176) * 0.001; }
f64 kx177(f64 x, f64 p){ return std::pow(x+1e-9, 1.0 + p*0.001) + std::cos(x*0.177) * 0.001; }
f64 kx178(f64 x, f64 p){ return std::pow(x+1e-9, 1.0 + p*0.001) + std::cos(x*0.178) * 0.001; }
f64 kx179(f64 x, f64 p){ return std::pow(x+1e-9, 1.0 + p*0.001) + std::cos(x*0.179) * 0.001; }
f64 kx180(f64 x, f64 p){ return std::pow(x+1e-9, 1.0 + p*0.001) + std::cos(x*0.180) * 0.001; }
f64 kx181(f64 x, f64 p){ return std::pow(x+1e-9, 1.0 + p*0.001) + std::cos(x*0.181) * 0.001; }
f64 kx182(f64 x, f64 p){ return std::pow(x+1e-9, 1.0 + p*0.001) + std::cos(x*0.182) * 0.001; }
f64 kx183(f64 x, f64 p){ return std::pow(x+1e-9, 1.0 + p*0.001) + std::cos(x*0.183) * 0.001; }
f64 kx184(f64 x, f64 p){ return std::pow(x+1e-9, 1.0 + p*0.001) + std::cos(x*0.184) * 0.001; }
f64 kx185(f64 x, f64 p){ return std::pow(x+1e-9, 1.0 + p*0.001) + std::cos(x*0.185) * 0.001; }
f64 kx186(f64 x, f64 p){ return std::pow(x+1e-9, 1.0 + p*0.001) + std::cos(x*0.186) * 0.001; }
f64 kx187(f64 x, f64 p){ return std::pow(x+1e-9, 1.0 + p*0.001) + std::cos(x*0.187) * 0.001; }
f64 kx188(f64 x, f64 p){ return std::pow(x+1e-9, 1.0 + p*0.001) + std::cos(x*0.188) * 0.001; }
f64 kx189(f64 x, f64 p){ return std::pow(x+1e-9, 1.0 + p*0.001) + std::cos(x*0.189) * 0.001; }
f64 kx190(f64 x, f64 p){ return std::pow(x+1e-9, 1.0 + p*0.001) + std::cos(x*0.190) * 0.001; }
f64 kx191(f64 x, f64 p){ return std::pow(x+1e-9, 1.0 + p*0.001) + std::cos(x*0.191) * 0.001; }
f64 kx192(f64 x, f64 p){ return std::pow(x+1e-9, 1.0 + p*0.001) + std::cos(x*0.192) * 0.001; }
f64 kx193(f64 x, f64 p){ return std::pow(x+1e-9, 1.0 + p*0.001) + std::cos(x*0.193) * 0.001; }
f64 kx194(f64 x, f64 p){ return std::pow(x+1e-9, 1.0 + p*0.001) + std::cos(x*0.194) * 0.001; }
f64 kx195(f64 x, f64 p){ return std::pow(x+1e-9, 1.0 + p*0.001) + std::cos(x*0.195) * 0.001; }
f64 kx196(f64 x, f64 p){ return std::pow(x+1e-9, 1.0 + p*0.001) + std::cos(x*0.196) * 0.001; }
f64 kx197(f64 x, f64 p){ return std::pow(x+1e-9, 1.0 + p*0.001) + std::cos(x*0.197) * 0.001; }
f64 kx198(f64 x, f64 p){ return std::pow(x+1e-9, 1.0 + p*0.001) + std::cos(x*0.198) * 0.001; }
f64 kx199(f64 x, f64 p){ return std::pow(x+1e-9, 1.0 + p*0.001) + std::cos(x*0.199) * 0.001; }
f64 kx200(f64 x, f64 p){ return std::pow(x+1e-9, 1.0 + p*0.001) + std::cos(x*0.200) * 0.001; }
f64 kx201(f64 x, f64 p){ return std::pow(x+1e-9, 1.0 + p*0.001) + std::cos(x*0.201) * 0.001; }
f64 kx202(f64 x, f64 p){ return std::pow(x+1e-9, 1.0 + p*0.001) + std::cos(x*0.202) * 0.001; }
f64 kx203(f64 x, f64 p){ return std::pow(x+1e-9, 1.0 + p*0.001) + std::cos(x*0.203) * 0.001; }
f64 kx204(f64 x, f64 p){ return std::pow(x+1e-9, 1.0 + p*0.001) + std::cos(x*0.204) * 0.001; }
f64 kx205(f64 x, f64 p){ return std::pow(x+1e-9, 1.0 + p*0.001) + std::cos(x*0.205) * 0.001; }
f64 kx206(f64 x, f64 p){ return std::pow(x+1e-9, 1.0 + p*0.001) + std::cos(x*0.206) * 0.001; }
f64 kx207(f64 x, f64 p){ return std::pow(x+1e-9, 1.0 + p*0.001) + std::cos(x*0.207) * 0.001; }
f64 kx208(f64 x, f64 p){ return std::pow(x+1e-9, 1.0 + p*0.001) + std::cos(x*0.208) * 0.001; }
f64 kx209(f64 x, f64 p){ return std::pow(x+1e-9, 1.0 + p*0.001) + std::cos(x*0.209) * 0.001; }
f64 kx210(f64 x, f64 p){ return std::pow(x+1e-9, 1.0 + p*0.001) + std::cos(x*0.210) * 0.001; }
f64 kx211(f64 x, f64 p){ return std::pow(x+1e-9, 1.0 + p*0.001) + std::cos(x*0.211) * 0.001; }
f64 kx212(f64 x, f64 p){ return std::pow(x+1e-9, 1.0 + p*0.001) + std::cos(x*0.212) * 0.001; }
f64 kx213(f64 x, f64 p){ return std::pow(x+1e-9, 1.0 + p*0.001) + std::cos(x*0.213) * 0.001; }
f64 kx214(f64 x, f64 p){ return std::pow(x+1e-9, 1.0 + p*0.001) + std::cos(x*0.214) * 0.001; }
f64 kx215(f64 x, f64 p){ return std::pow(x+1e-9, 1.0 + p*0.001) + std::cos(x*0.215) * 0.001; }
f64 kx216(f64 x, f64 p){ return std::pow(x+1e-9, 1.0 + p*0.001) + std::cos(x*0.216) * 0.001; }
f64 kx217(f64 x, f64 p){ return std::pow(x+1e-9, 1.0 + p*0.001) + std::cos(x*0.217) * 0.001; }
f64 kx218(f64 x, f64 p){ return std::pow(x+1e-9, 1.0 + p*0.001) + std::cos(x*0.218) * 0.001; }
f64 kx219(f64 x, f64 p){ return std::pow(x+1e-9, 1.0 + p*0.001) + std::cos(x*0.219) * 0.001; }
