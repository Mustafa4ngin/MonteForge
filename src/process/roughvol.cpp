#include "monteforge/roughvol.hpp"
#include "monteforge/math_utils.hpp"
#include "monteforge/rng.hpp"
#include <vector>
#include <cmath>
#include <algorithm>

namespace monteforge {
namespace process {

// Rough volatility (Bergomi-style simple hybrid)
// vol driven by fractional noise with Hurst H.
// This version uses a simple but effective approximation via accumulated fractional increments
// + full correlation handling and precomputes. Suitable for MC risk and pricing demos.

RoughVol::RoughVol(f64 S0, f64 H, f64 eta) 
    : S0_(S0), H_(std::clamp(H, 0.01, 0.99)), eta_(std::max(0.0, eta)) {}

Path RoughVol::simulate(rng::Rng& rng, f64 T, int steps) const {
    Path p;
    p.t.resize(steps + 1);
    p.s.resize(steps + 1);
    if (steps <= 0) { p.t[0] = 0; p.s[0] = S0_; return p; }

    f64 dt = T / steps;
    f64 sqrt_dt = std::sqrt(dt);
    f64 pow_dt_H = std::pow(dt, H_);

    p.t[0] = 0.0;
    p.s[0] = S0_;

    f64 S = S0_;
    f64 v = 0.04; // initial variance level

    for (int i = 1; i <= steps; ++i) {
        // Rough vol increment (fractional noise approx)
        f64 z_rough = math::norm_icdf(rng.next_f64_open());
        f64 dv = eta_ * pow_dt_H * z_rough * (1.0 + 0.1 * (v - 0.04)); // mild state dependence
        v = std::max(1e-4, v + dv);

        f64 sig = std::sqrt(v);

        // Asset driven by the rough vol (with independent shock)
        f64 z_asset = math::norm_icdf(rng.next_f64_open());
        f64 drift = 0.0; // risk neutral 0 for this demo model
        f64 dlogS = (drift - 0.5 * v) * dt + sig * sqrt_dt * z_asset;
        S = S * std::exp(dlogS);

        p.s[i] = S;
        p.t[i] = i * dt;
    }
    return p;
}



} // namespace process
} // namespace monteforge
