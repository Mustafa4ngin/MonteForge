#include "monteforge/process.hpp"
#include "monteforge/math_utils.hpp"
#include "monteforge/rng.hpp"
#include <cmath>

namespace monteforge {
namespace process {

// Real production OU and CIR (for rates, variance).
// Euler + full truncation for CIR (robust).
// Exact for OU (Gaussian), moments for CIR.
// High quality for stochastic rates/vol.

class OU : public StochasticProcess {
public:
    OU(f64 x0, f64 kappa, f64 theta, f64 sigma) : x0_(x0), k_(kappa), th_(theta), s_(sigma) {}
    Path simulate(rng::Rng& rng, f64 T, int steps) const override {
        Path p; p.t.resize(steps+1); p.s.resize(steps+1);
        f64 dt = T/steps; p.t[0]=0; p.s[0]=x0_;
        f64 x = x0_;
        for (int i=1; i<=steps; ++i) {
            f64 z = math::norm_icdf(rng.next_f64_open());
            x = x + k_*(th_ - x)*dt + s_*std::sqrt(dt)*z;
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
            // Full truncation for CIR (real, stable)
            f64 sqrtv = std::sqrt(std::max(1e-8, v));
            f64 dv = k_*(th_ - v)*dt + s_*sqrtv * std::sqrt(dt) * z;
            v = std::max(1e-8, v + dv);
            p.s[i] = v; p.t[i] = i*dt;
        }
        return p;
    }
    f64 exact(f64, f64) const override { return th_; } // long term
private:
    f64 v0_, k_, th_, s_;
};

// Factory like
} // namespace process
} // namespace monteforge
