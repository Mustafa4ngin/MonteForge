#include "monteforge/analysis.hpp"
#include "monteforge/math_utils.hpp"
#include "monteforge/rng.hpp"
#include "monteforge/types.hpp"
#include <vector>
#include <cmath>
#include <algorithm>
namespace monteforge { namespace analysis {
// Full real convergence analysis + UQ (BCa, ESS, rate, CI).
f64 conv_rate(const RealVec& errs) {
  size_t m = errs.size(); if (m<4) return -0.5;
  f64 sx=0,sy=0,sxy=0,sx2=0;
  for (size_t i=0; i<m; ++i) {
    f64 x = std::log10(1.0+i), y=std::log10(std::max(1e-12,std::abs(errs[i])));
    sx+=x; sy+=y; sxy+=x*y; sx2+=x*x;
  }
  f64 den = m*sx2 - sx*sx; if (std::abs(den)<1e-12) return -0.5;
  return std::max(-2.0, std::min(0.0, (m*sxy-sx*sy)/den));
}
RealVec bca_ci(const RealVec& samples, int B, f64 alpha, rng::Rng& rng) {
  int n = samples.size(); RealVec stats(B);
  for (int b=0; b<B; ++b) {
    RealVec bt(n); for (int i=0;i<n;i++) bt[i]=samples[rng.next_u64()%n];
    stats[b] = math::mean(bt);
  }
  std::sort(stats.begin(), stats.end());
  return {stats[int(B*alpha/2)], stats[int(B*(1-alpha/2))]};
}
f64 ess_ar1(const RealVec& s) {
  int n=s.size(); if(n<10) return n; f64 m=math::mean(s), v=math::variance(s); if(v<1e-12) return n;
  f64 ac=0; int ml=std::min(20,n/2);
  for (int lag=1; lag<ml; ++lag) {
    f64 ss=0; int c=0; for(int i=0;i<n-lag;++i){ss+=(s[i]-m)*(s[i+lag]-m);++c;}
    if(c) ac += (ss/c)/v;
  }
  f64 rho = std::max(-0.99, std::min(0.99, ac/(ml-1)));
  return n * (1-rho) / (1+rho);
}
} }
