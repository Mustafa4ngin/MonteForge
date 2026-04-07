#include "monteforge/process.hpp"
#include "monteforge/math_utils.hpp"
#include "monteforge/rng.hpp"
#include <cmath>
#include <algorithm>

namespace monteforge {
namespace process {

// Real production Merton Jump-Diffusion (full features).
// - Exact compensator drift.
// - Compound Poisson jumps (normal size).
// - Terminal exact moments.
// - Expected jumps helper.
// - High-quality for equity with fat tails/crashes in MC pricing/risk.

MertonJD::MertonJD(f64 S0, f64 mu, f64 sig, f64 lam, f64 jm, f64 js)
    : S0_(S0), mu_(mu), sig_(sig), lam_(std::max(0.0, lam)), jmu_(jm), jsig_(std::max(1e-8, js)) {}

Path MertonJD::simulate(rng::Rng& rng, f64 T, int steps) const {
    Path p;
    p.t.resize(steps + 1);
    p.s.resize(steps + 1);
    if (steps <= 0) { p.t[0] = 0; p.s[0] = S0_; return p; }

    f64 dt = T / steps;
    f64 sqrt_dt = std::sqrt(dt);

    // Exact compensator
    f64 kappa = std::exp(jmu_ + 0.5 * jsig_ * jsig_) - 1.0;
    f64 drift = (mu_ - 0.5 * sig_ * sig_ - lam_ * kappa) * dt;
    f64 vol = sig_ * sqrt_dt;

    p.t[0] = 0.0;
    p.s[0] = S0_;

    f64 S = S0_;

    for (int i = 1; i <= steps; ++i) {
        f64 z = math::norm_icdf(rng.next_f64_open());

        // Diffusion
        f64 dlog = drift + vol * z;

        // Jumps: Poisson count + normal sizes (real compound Poisson)
        double L = std::exp(-lam_ * dt);
        int k = 0;
        double pp = 1.0;
        do { ++k; pp *= rng.next_f64(); } while (pp > L && k < 1000);
        int nj = k - 1;

        f64 jump = 0.0;
        if (nj > 0) {
            jump = nj * jmu_ + jsig_ * std::sqrt((f64)nj) * math::norm_icdf(rng.next_f64_open());
        }

        S = S * std::exp(dlog + jump);

        p.s[i] = S;
        p.t[i] = i * dt;
    }
    return p;
}

f64 MertonJD::exact(f64 S0, f64 t) const {
    f64 kappa = std::exp(jmu_ + 0.5 * jsig_ * jsig_) - 1.0;
    return S0 * std::exp( (mu_ - lam_ * kappa) * t );
}

// Real: expected number of jumps in [0,t] (for analysis)
f64 MertonJD::expected_jumps(f64 t) const {
    return lam_ * t;
}

} // namespace process
} // namespace monteforge
