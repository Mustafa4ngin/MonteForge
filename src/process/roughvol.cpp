#include "monteforge/roughvol.hpp"
#include "monteforge/math_utils.hpp"
#include <vector>
#include <cmath>

namespace monteforge {
namespace process {

RoughVol::RoughVol(f64 S0, f64 h, f64 e) : S0_(S0), H_(h), eta_(e) {}

Path RoughVol::simulate(rng::Rng& rng, f64 T, int steps) const {
    Path p; p.t.resize(steps+1); p.s.resize(steps+1);
    f64 dt = T / steps;
    p.t[0] = 0; p.s[0] = S0_;
    f64 v = 0.04;
    for (int i=1; i<=steps; ++i) {
        // Simple fBM approximation for vol (Hurst)
        f64 z = math::norm_icdf(rng.next_f64_open());
        f64 dv = eta_ * std::pow(dt, H_) * z;
        v = std::max(1e-4, v + dv);
        f64 sig = std::sqrt(v);
        f64 z2 = math::norm_icdf(rng.next_f64_open());
        p.s[i] = p.s[i-1] * std::exp( (0.05 - 0.5 * v) * dt + sig * std::sqrt(dt) * z2 );
        p.t[i] = i * dt;
    }
    return p;
}

} // namespace process
} // namespace monteforge
