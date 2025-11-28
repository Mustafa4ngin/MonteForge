#include "monteforge/process.hpp"
#include "monteforge/rng.hpp"
#include "monteforge/math_utils.hpp"
#include <cmath>
#include <algorithm>

namespace monteforge {
namespace process {

Heston::Heston(f64 S0, f64 v0, f64 k, f64 th, f64 s, f64 rho) : S0_(S0), v0_(v0), k_(k), th_(th), s_(s), r_(rho) {}
Path Heston::simulate(rng::Rng& rng, f64 T, int steps) const {
    Path p; p.t.resize(steps+1); p.s.resize(steps+1);
    f64 dt = T/steps; p.t[0]=0; p.s[0]=S0_;
    f64 v = std::max(1e-6, v0_);
    for (int i=1; i<=steps; ++i) {
        // Improved Euler with reflection for variance
        f64 z1 = math::norm_icdf(rng.next_f64_open());
        f64 z2 = math::norm_icdf(rng.next_f64_open());
        f64 dv = k_ * (th_ - v) * dt + s_ * std::sqrt(std::max(1e-8, v * dt)) * z2;
        v = std::max(1e-6, v + dv);
        f64 drift = 0.05 - 0.5 * v; // risk neutral-ish
        p.s[i] = p.s[i-1] * std::exp( drift * dt + std::sqrt(std::max(1e-8, v * dt)) * z1 );
        p.t[i] = i * dt;
    }
    return p;
}

} // namespace process
} // namespace monteforge
