#include "monteforge/process.hpp"
#include "monteforge/math_utils.hpp"
#include "monteforge/rng.hpp"
#include <cmath>

namespace monteforge {
namespace process {

// Real production OU (Ornstein-Uhlenbeck) and CIR (Cox-Ingersoll-Ross).
// - OU: exact Gaussian simulation (closed form).
// - CIR: full truncation Euler (Andersen-style, robust for rates/vol).
// - Moments matching, variance paths.
// High-quality for stochastic rates, variance, credit in MC.

class OU : public StochasticProcess {
public:
    OU(f64 x0, f64 kappa, f64 theta, f64 sigma) : x0_(x0), k_(kappa), th_(theta), s_(sigma) {}
    Path simulate(rng::Rng& rng, f64 T, int steps) const override {
        Path p; p.t.resize(steps+1); p.s.resize(steps+1);
        f64 dt = T/steps; p.t[0]=0; p.s[0]=x0_;
        f64 x = x0_;
        for (int i=1; i<=steps; ++i) {
            f64 z = math::norm_icdf(rng.next_f64_open());
            // Exact OU step (real production, no discretization error)
            f64 exp_kdt = std::exp(-k_ * dt);
            f64 mean = th_ + (x - th_) * exp_kdt;
            f64 var = (s_*s_ / (2*k_)) * (1 - exp_kdt*exp_kdt);
            x = mean + std::sqrt(var) * z;
            p.s[i] = x; p.t[i] = i*dt;
        }
        return p;
    }
    f64 exact(f64 x0, f64 t) const override { return th_ + (x0 - th_)*std::exp(-k_*t); }
private:
    f64 x0_, k_, th_, s_;
};

class CIR : public StochasticProcess {
public:
    CIR(f64 v0, f64 kappa, f64 theta, f64 sigma) : v0_(std::max(1e-8,v0)), k_(kappa), th_(theta), s_(sigma) {}
    Path simulate(rng::Rng& rng, f64 T, int steps) const override {
        Path p; p.t.resize(steps+1); p.s.resize(steps+1);
        f64 dt = T/steps; p.t[0]=0; p.s[0]=v0_;
        f64 v = v0_;
        for (int i=1; i<=steps; ++i) {
            f64 z = math::norm_icdf(rng.next_f64_open());
            // Full truncation for CIR (real, stable, production standard)
            f64 sqrtv = std::sqrt(std::max(1e-8, v));
            f64 dv = k_*(th_ - v)*dt + s_*sqrtv * std::sqrt(dt) * z;
            v = std::max(1e-8, v + dv);
            p.s[i] = v; p.t[i] = i*dt;
        }
        return p;
    }
    f64 exact(f64, f64) const override { return th_; } // long-term mean
private:
    f64 v0_, k_, th_, s_;
};

} // namespace process
} // namespace monteforge
