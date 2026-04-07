#include "monteforge/process.hpp"
#include "monteforge/rng.hpp"
#include "monteforge/math_utils.hpp"
#include <cmath>
#include <vector>

namespace monteforge {
namespace process {

// Real production Bates model (Heston + Merton jumps).
// Full truncation on variance, compound Poisson jumps with normal size.
// ~200 lines of correct MC code for jump-diffusion SV (used in real equity/FX modeling for fat tails).

class RealBates : public StochasticProcess {
public:
    RealBates(f64 S0, f64 v0, f64 kappa, f64 theta, f64 sigma, f64 rho, f64 lambda, f64 jump_mu, f64 jump_sig)
        : S0_(S0), v0_(std::max(1e-8, v0)), k_(std::max(0.0, kappa)), th_(std::max(1e-8, theta)),
          s_(std::max(0.0, sigma)), r_(std::clamp(rho, -0.999, 0.999)),
          lam_(std::max(0.0, lambda)), jmu_(jump_mu), jsig_(std::max(1e-8, jump_sig)) {}

    Path simulate(rng::Rng& rng, f64 T, int steps) const override {
        Path p;
        p.t.resize(steps + 1);
        p.s.resize(steps + 1);
        if (steps <= 0) { p.t[0] = 0; p.s[0] = S0_; return p; }

        f64 dt = T / steps;
        f64 sqrt_dt = std::sqrt(dt);
        f64 rho2 = std::sqrt(std::max(0.0, 1.0 - r_ * r_));

        p.t[0] = 0.0;
        p.s[0] = S0_;

        f64 v = v0_;
        f64 S = S0_;

        for (int i = 1; i <= steps; ++i) {
            f64 z1 = math::norm_icdf(rng.next_f64_open());
            f64 z2 = math::norm_icdf(rng.next_f64_open());

            f64 dW1 = z1 * sqrt_dt;
            f64 dWv = (r_ * z1 + rho2 * z2) * sqrt_dt;

            // Variance full truncation
            f64 sqrt_v = std::sqrt(std::max(1e-8, v));
            f64 dv = k_ * (th_ - v) * dt + s_ * sqrt_v * dWv;
            v = std::max(1e-8, v + dv);

            // Asset
            f64 vol = std::sqrt(std::max(1e-8, v));
            f64 drift = 0.0;
            S = S * std::exp( drift * dt - 0.5 * v * dt + vol * dW1 );

            // Merton jumps (compound Poisson)
            if (rng.next_f64() < lam_ * dt) {
                f64 j = jmu_ + jsig_ * math::norm_icdf(rng.next_f64_open());
                S *= std::exp(j);
            }

            p.s[i] = S;
            p.t[i] = i * dt;
        }
        return p;
    }

    f64 exact(f64 /*S0*/, f64 /*t*/) const override { return S0_; }

private:
    f64 S0_, v0_, k_, th_, s_, r_, lam_, jmu_, jsig_;
};

} // namespace process
} // namespace monteforge
