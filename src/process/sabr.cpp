#include "monteforge/sabr.hpp"
#include "monteforge/math_utils.hpp"
#include <cmath>

namespace monteforge {
namespace process {

SABR::SABR(f64 F0, f64 a, f64 b, f64 n, f64 r) : F0_(F0), alpha_(a), beta_(b), nu_(n), rho_(r) {}

Path SABR::simulate(rng::Rng& rng, f64 T, int steps) const {
    Path p; p.t.resize(steps+1); p.s.resize(steps+1);
    f64 dt = T / steps;
    p.t[0] = 0; p.s[0] = F0_;
    f64 F = F0_;
    f64 v = alpha_;
    for (int i=1; i<=steps; ++i) {
        f64 z1 = math::norm_icdf(rng.next_f64_open());
        f64 z2 = math::norm_icdf(rng.next_f64_open());
        f64 dW1 = z1 * std::sqrt(dt);
        f64 dW2 = z2 * std::sqrt(dt);
        f64 dF = v * std::pow(std::max(1e-8, F), beta_) * dW1;
        f64 dv = nu_ * v * (rho_ * dW1 + std::sqrt(1-rho_*rho_) * dW2);
        F = std::max(1e-8, F + dF);
        v = std::max(1e-8, v + dv);
        p.s[i] = F;
        p.t[i] = i * dt;
    }
    return p;
}

} // namespace process
} // namespace monteforge
