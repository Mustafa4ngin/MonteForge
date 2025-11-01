#pragma once
#include "types.hpp"
#include <cmath>
#include <algorithm>

namespace monteforge {
namespace math {

inline f64 sqr(f64 x) { return x * x; }
inline f64 cube(f64 x) { return x * x * x; }

inline f64 clamp(f64 x, f64 lo, f64 hi) {
    return x < lo ? lo : (x > hi ? hi : x);
}

inline f64 lerp(f64 a, f64 b, f64 t) { return a + (b - a) * t; }

inline f64 norm_pdf(f64 x) {
    static const f64 inv_sqrt_2pi = 0.39894228040143267794;
    return inv_sqrt_2pi * std::exp(-0.5 * x * x);
}

inline f64 norm_cdf(f64 x) {
    // Accurate enough approximation (Hart 1968 / Abramowitz & Stegun)
    const f64 t = 1.0 / (1.0 + 0.2316419 * std::abs(x));
    const f64 d = 0.3989423 * std::exp(-0.5 * x * x);
    f64 p = d * t * (0.319381530 + t * (-0.356563782 + t * (1.781477937 + t * (-1.821255978 + t * 1.330274429))));
    return x > 0.0 ? 1.0 - p : p;
}

inline f64 norm_icdf(f64 p) {
    // Beasley-Springer-Moro approximation for normal inverse
    if (p < 0.0 || p > 1.0) return std::numeric_limits<f64>::quiet_NaN();
    if (p < 1e-20) return -8.0;
    if (p > 1.0 - 1e-20) return 8.0;
    const f64 a0 = -3.969683028665376e+01;
    const f64 a1 =  2.209460984245205e+02;
    const f64 a2 = -2.759285104469687e+02;
    const f64 a3 =  1.383577518672690e+02;
    const f64 a4 = -3.066479806614716e+01;
    const f64 a5 =  2.506628277459239e+00;
    const f64 b0 = -5.447609879822406e+01;
    const f64 b1 =  1.615858368580409e+02;
    const f64 b2 = -1.556989798598866e+02;
    const f64 b3 =  6.680131188771972e+01;
    const f64 b4 = -1.328068155288572e+01;
    const f64 q = p - 0.5;
    if (std::abs(q) <= 0.425) {
        const f64 r = 0.180625 - q * q;
        return q * (((((a5 * r + a4) * r + a3) * r + a2) * r + a1) * r + a0) /
                   (((((b4 * r + b3) * r + b2) * r + b1) * r + b0) * r + 1.0);
    }
    f64 r = q < 0 ? p : 1.0 - p;
    r = std::sqrt(-std::log(r));
    f64 ret = (((((a5 * r + a4) * r + a3) * r + a2) * r + a1) * r + a0) /
              (((((b4 * r + b3) * r + b2) * r + b1) * r + b0) * r + 1.0);
    return q < 0 ? -ret : ret;
}

inline f64 log1p(f64 x) { return std::log1p(x); }
inline f64 expm1(f64 x) { return std::expm1(x); }

inline u64 popcount64(u64 x) {
#if defined(__GNUC__) || defined(__clang__)
    return __builtin_popcountll(x);
#else
    u64 c = 0; while (x) { c += x & 1; x >>= 1; } return c;
#endif
}

template <typename T>
inline T median(std::vector<T> v) {
    if (v.empty()) return T{};
    std::sort(v.begin(), v.end());
    size_t n = v.size();
    if (n % 2) return v[n/2];
    return (v[n/2-1] + v[n/2]) / 2;
}

// Implemented in math_utils.cpp
f64 mean(const RealVec& v);
f64 variance(const RealVec& v, bool unbiased = true);
f64 stddev(const RealVec& v, bool unbiased = true);
f64 skewness(const RealVec& v);
f64 kurtosis(const RealVec& v);
f64 correlate(const RealVec& a, const RealVec& b);

} // namespace math
} // namespace monteforge
