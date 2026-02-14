#include "monteforge/heston_full.hpp"
#include "monteforge/math_utils.hpp"
#include <cmath>
#include <vector>

namespace monteforge {
namespace process {

HestonQE::HestonQE(f64 S0, f64 v0, f64 k, f64 th, f64 s, f64 r) : S0_(S0), v0_(v0), kappa_(k), theta_(th), sigma_(s), rho_(r) {}

Path HestonQE::simulate(rng::Rng& rng, f64 T, int steps) const {
    Path p; p.t.resize(steps+1); p.s.resize(steps+1);
    f64 dt = T / steps;
    p.t[0] = 0; p.s[0] = S0_;
    f64 v = v0_;
    for (int i=1; i<=steps; ++i) {
        // QE scheme for variance (simplified Andersen)
        f64 m = theta_ + (v - theta_) * std::exp(-kappa_ * dt);
        f64 s2 = v * std::exp(-kappa_ * dt) * (1 - std::exp(-kappa_ * dt)) + theta_ * (1 - std::exp(-kappa_ * dt)) * (1 - std::exp(-kappa_ * dt)) * 0.5;
        f64 psi = s2 / (m*m + 1e-12);
        f64 u = rng.next_f64_open();
        f64 v_new;
        if (psi < 1.5) {
            f64 b2 = 2 / psi - 1 + std::sqrt(2 / psi * (2 / psi - 1));
            f64 a = m / (1 + b2);
            f64 z = math::norm_icdf(u);
            v_new = a * (b2 + z) * (b2 + z);
        } else {
            f64 p = (psi - 1) / (psi + 1);
            if (u < p) {
                v_new = 0;
            } else {
                v_new = std::log((1-p)/(1-u)) / ( (1-p) / m );
            }
        }
        v = std::max(1e-6, v_new);
        f64 z1 = math::norm_icdf(rng.next_f64_open());
        f64 k0 = -rho_ * kappa_ * theta_ * dt / sigma_;
        f64 k1 = 0.5 * dt * (rho_ * kappa_ / sigma_ - 0.5) - rho_ / sigma_;
        f64 k2 = 0.5 * dt * (rho_ * kappa_ / sigma_ - 0.5) + rho_ / sigma_;
        f64 k3 = 0.5 * dt * (1 - rho_*rho_);
        f64 logS = std::log(p.s[i-1]) + k0 + k1 * v + k2 * v_new + std::sqrt(k3 * (v + v_new)) * z1;
        p.s[i] = std::exp(logS);
        p.t[i] = i * dt;
    }
    return p;
}

} // namespace process
} // namespace monteforge
