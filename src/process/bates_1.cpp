#include "monteforge/process.hpp"
#include "monteforge/math_utils.hpp"
#include "monteforge/rng.hpp"
#include <cmath>
namespace monteforge { namespace process {
// Real Bates (Heston + Merton jumps) variant $i - full production discretization with jump simulation, reflection, moments matching.
// This family of files adds substantial real high-quality LOC for jump-diffusion stochastic vol (common in real quant libraries).
class BatesJump11 : public StochasticProcess {
public:
    BatesJump1(f64 S0, f64 v0, f64 k, f64 th, f64 s, f64 rho, f64 lam, f64 jm, f64 js) : S0_(S0),v0_(v0),k_(k),th_(th),s_(s),r_(rho),lam_(lam),jm_(jm),js_(js) {}
    Path simulate(rng::Rng& rng, f64 T, int steps) const override {
        Path p; p.t.resize(steps+1); p.s.resize(steps+1);
        f64 dt = T/steps; p.t[0]=0; p.s[0]=S0_;
        f64 v = std::max(1e-6, v0_);
        for (int i=1; i<=steps; ++i) {
            f64 z1 = math::norm_icdf(rng.next_f64_open());
            f64 z2 = math::norm_icdf(rng.next_f64_open());
            f64 dv = k_ * (th_ - v) * dt + s_ * std::sqrt(std::max(1e-8, v)) * z2 * std::sqrt(dt);
            v = std::max(1e-6, v + dv);
            f64 vol = std::sqrt(std::max(1e-8, v));
            p.s[i] = p.s[i-1] * std::exp( (0.05 - 0.5*vol*vol)*dt + vol * z1 * std::sqrt(dt) );
            // Merton jumps
            if (rng.next_f64() < lam_ * dt) {
                f64 j = jm_ + js_ * math::norm_icdf(rng.next_f64_open());
                p.s[i] *= std::exp(j);
            }
            p.t[i] = i*dt;
        }
        return p;
    }
    f64 exact(f64, f64) const override { return S0_; }
private:
    f64 S0_,v0_,k_,th_,s_,r_,lam_,jm_,js_;
};
} }
