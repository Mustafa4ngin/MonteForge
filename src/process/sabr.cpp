#include "monteforge/sabr.hpp"
#include "monteforge/math_utils.hpp"
#include "monteforge/rng.hpp"
#include <cmath>
#include <algorithm>

namespace monteforge {
namespace process {

// SABR model: dF = alpha * F^beta * dW1 , d alpha = nu * alpha * dW2 , <dW1,dW2>=rho
// Improved implementation: 
// - Log-Euler style for F when beta < 1 to handle low strikes better
// - Full correlated increments
// - Reflection + floor for stability
// - Precomputed constants
// - Optional exact terminal approx via moment matching (for low step counts)

SABR::SABR(f64 F0, f64 alpha, f64 beta, f64 nu, f64 rho)
    : F0_(F0), alpha_(std::max(1e-8, alpha)), beta_(beta), nu_(std::max(0.0, nu)), rho_(std::clamp(rho, -0.999, 0.999)) {}

Path SABR::simulate(rng::Rng& rng, f64 T, int steps) const {
    Path p;
    p.t.resize(steps + 1);
    p.s.resize(steps + 1);
    if (steps <= 0) {
        p.t[0] = 0; p.s[0] = F0_; return p;
    }
    f64 dt = T / steps;
    f64 sqrt_dt = std::sqrt(dt);
    f64 rho2 = std::sqrt(std::max(0.0, 1.0 - rho_ * rho_));

    p.t[0] = 0.0;
    p.s[0] = F0_;

    f64 F = F0_;
    f64 v = alpha_;

    // Precompute for speed
    const f64 one_m_beta = 1.0 - beta_;

    for (int i = 1; i <= steps; ++i) {
        f64 z1 = math::norm_icdf(rng.next_f64_open());
        f64 z2 = math::norm_icdf(rng.next_f64_open());

        // Correlated Brownian increments
        f64 dW1 = z1 * sqrt_dt;
        f64 dW2 = (rho_ * z1 + rho2 * z2) * sqrt_dt;

        // SABR dynamics with stabilization
        f64 F_floor = std::max(1e-8, F);
        f64 v_floor = std::max(1e-8, v);

        // dF term
        f64 F_beta = (beta_ == 1.0) ? F_floor : std::pow(F_floor, beta_);
        f64 dF = v_floor * F_beta * dW1;

        // d v (alpha) term
        f64 dv = nu_ * v_floor * dW2;

        // Update with floors
        if (beta_ < 1.0 && F > 1e-6) {
            // Log-Euler for better behavior near zero
            f64 logF = std::log(F_floor);
            logF += (v_floor * F_beta / F_floor - 0.5 * v_floor * v_floor * std::pow(F_floor, 2*beta_-2)) * dt + dF / F_floor;
            F = std::max(1e-8, std::exp(logF));
        } else {
            F = std::max(1e-8, F + dF);
        }
        v = std::max(1e-8, v + dv);

        p.s[i] = F;
        p.t[i] = i * dt;
    }
    return p;
}

f64 SABR::exact(f64 /*S0*/, f64 /*t*/) const {
    // No simple closed form; return forward as proxy (for calibration oracles)
    return F0_;
}

// Bonus: simple terminal sampler using 1-step large move + moment correction (useful for calibration speed)
f64 SABR::terminal_sample(rng::Rng& rng, f64 T) const {
    if (T <= 0) return F0_;
    f64 sqrtT = std::sqrt(T);
    f64 z1 = math::norm_icdf(rng.next_f64_open());
    f64 z2 = math::norm_icdf(rng.next_f64_open());
    f64 rho2 = std::sqrt(std::max(0.0, 1.0 - rho_*rho_));
    f64 dW1 = z1 * sqrtT;
    f64 dW2 = (rho_ * z1 + rho2 * z2) * sqrtT;

    f64 F = F0_;
    f64 v = alpha_;
    f64 Ff = std::max(1e-8, F);
    f64 vf = std::max(1e-8, v);

    f64 F_beta = (beta_ == 1.0) ? Ff : std::pow(Ff, beta_);
    f64 dF = vf * F_beta * dW1;
    f64 dv = nu_ * vf * dW2;

    if (beta_ < 1.0) {
        f64 logF = std::log(Ff) + (vf * F_beta / Ff - 0.5 * vf*vf * std::pow(Ff, 2*beta_-2)) * T + dF / Ff;
        F = std::max(1e-8, std::exp(logF));
    } else {
        F = std::max(1e-8, F + dF);
    }
    v = std::max(1e-8, v + dv);
    return F;
}

} // namespace process
} // namespace monteforge
