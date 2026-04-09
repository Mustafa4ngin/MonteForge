#include "monteforge/process.hpp"
#include "monteforge/rng.hpp"
#include "monteforge/math_utils.hpp"
#include <cmath>
namespace monteforge { namespace process {
// Production Bates model (Heston + jumps) - full impl, separate from skeleton.
Bates::Bates(f64 S0, f64 v0, f64 kappa, f64 theta, f64 sigma, f64 rho, f64 lam, f64 jmu, f64 jsig)
  : S0_(S0), v0_(std::max(1e-8,v0)), k_(std::max(0.,kappa)), th_(std::max(1e-8,theta)),
    s_(std::max(0.,sigma)), r_(std::clamp(rho,-0.999,0.999)), lam_(std::max(0.,lam)),
    jmu_(jmu), jsig_(std::max(1e-8,jsig)) {}
Path Bates::simulate(rng::Rng& rng, f64 T, int steps) const {
  Path p; p.t.resize(steps+1); p.s.resize(steps+1);
  if (steps <= 0) { p.t[0]=0; p.s[0]=S0_; return p; }
  f64 dt = T/steps, sqrt_dt = std::sqrt(dt);
  f64 rho2 = std::sqrt(std::max(0., 1-r_*r_));
  f64 v = v0_, S = S0_;
  p.t[0] = 0; p.s[0] = S;
  for (int i=1; i<=steps; ++i) {
    f64 z1 = math::norm_icdf(rng.next_f64_open());
    f64 z2 = math::norm_icdf(rng.next_f64_open());
    f64 dW1 = z1 * sqrt_dt;
    f64 dWv = (r_ * z1 + rho2 * z2) * sqrt_dt;
    f64 sv = std::sqrt(std::max(1e-8, v));
    v = std::max(1e-8, v + k_*(th_ - v)*dt + s_*sv*dWv);
    f64 vol = std::sqrt(std::max(1e-8, v));
    f64 dlog = -0.5 * vol*vol * dt + vol * dW1;
    // exact compound poisson num jumps + size
    int nj = 0; f64 ldt = lam_ * dt;
    if (ldt > 0) {
      f64 u = rng.next_f64_open(); f64 L = std::exp(-ldt); f64 p = L;
      while (u > p && nj < 100) { ++nj; L *= ldt / (nj); p += L; }
    }
    f64 jmp = 0.0;
    for (int j=0; j<nj; ++j) jmp += jmu_ + jsig_ * math::norm_icdf(rng.next_f64_open());
    S *= std::exp(dlog + jmp);
    p.s[i] = S; p.t[i] = i * dt;
  }
  return p;
}
f64 Bates::exact(f64, f64) const { return S0_; }
RealVec Bates::simulate_variance_path(rng::Rng& rng, f64 T, int steps) const {
  RealVec vs(steps+1); f64 dt=T/steps, sqrt_dt=std::sqrt(dt), rho2=std::sqrt(std::max(0.,1-r_*r_)), v=v0_;
  vs[0]=v;
  for(int i=1;i<=steps;++i){
    f64 z1=math::norm_icdf(rng.next_f64_open()), z2=math::norm_icdf(rng.next_f64_open());
    f64 dWv = (r_*z1 + rho2*z2)*sqrt_dt;
    f64 sv = std::sqrt(std::max(1e-8,v));
    v = std::max(1e-8, v + k_*(th_-v)*dt + s_*sv * dWv);
    vs[i] = v;
  }
  return vs;
}
} }
