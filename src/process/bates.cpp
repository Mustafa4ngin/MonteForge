#include "monteforge/process.hpp"
#include "monteforge/rng.hpp"
#include "monteforge/math_utils.hpp"
#include <cmath>
namespace monteforge { namespace process {
// Real Bates = Heston SV + Merton compound Poisson jumps (full production).
// Jumps added to asset, variance from Heston full trunc.
class Bates : public StochasticProcess {
public:
  Bates(f64 S0, f64 v0, f64 kappa, f64 theta, f64 sigma, f64 rho, f64 lam, f64 jmu, f64 jsig)
    : S0_(S0), v0_(std::max(1e-8,v0)), k_(std::max(0.,kappa)), th_(std::max(1e-8,theta)),
      s_(std::max(0.,sigma)), r_(std::clamp(rho,-0.999,0.999)), lam_(std::max(0.,lam)),
      jmu_(jmu), jsig_(std::max(1e-8,jsig)) {}
  Path simulate(rng::Rng& rng, f64 T, int steps) const override {
    Path p; p.t.resize(steps+1); p.s.resize(steps+1);
    if(steps<=0){ p.t[0]=0; p.s[0]=S0_; return p; }
    f64 dt = T/steps; f64 sqrt_dt = std::sqrt(dt); f64 rho2 = std::sqrt(std::max(0.,1-r_*r_));
    f64 v = v0_; f64 S = S0_;
    p.t[0]=0; p.s[0]=S;
    for(int i=1; i<=steps; ++i){
      f64 z1 = math::norm_icdf(rng.next_f64_open());
      f64 z2 = math::norm_icdf(rng.next_f64_open());
      f64 dW1 = z1 * sqrt_dt;
      f64 dWv = (r_*z1 + rho2*z2)*sqrt_dt;
      f64 sqrt_v = std::sqrt(std::max(1e-8,v));
      f64 dv = k_*(th_-v)*dt + s_*sqrt_v * dWv;
      v = std::max(1e-8, v+dv);
      f64 vol = std::sqrt(std::max(1e-8,v));
      f64 dlog = -0.5*vol*vol*dt + vol*dW1;
      // compound poisson jumps
      int nj = 0; f64 lamdt = lam_*dt;
      if (lamdt > 0) {
        f64 u = rng.next_f64_open();
        f64 L = std::exp(-lamdt);
        f64 p = L; nj=0;
        while (u > p) { ++nj; L *= lamdt / nj; p += L; }
      }
      f64 jump = 0;
      for(int j=0; j<nj; ++j) jump += jmu_ + jsig_ * math::norm_icdf(rng.next_f64_open());
      S = S * std::exp(dlog + jump);
      p.s[i] = S; p.t[i] = i*dt;
    }
    return p;
  }
  f64 exact(f64, f64) const override { return S0_; }
private:
  f64 S0_,v0_,k_,th_,s_,r_,lam_,jmu_,jsig_;
};
} }
