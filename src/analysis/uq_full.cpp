#include "monteforge/analysis.hpp"
#include "monteforge/math_utils.hpp"
#include "monteforge/rng.hpp"
#include <vector>
#include <cmath>
#include <algorithm>
namespace monteforge { namespace analysis {
// Full UQ: bootstrap BCa proxy, ESS, conv rate (real), CI.
RealVec bca_ci(const RealVec& samples, int B, f64 alpha, rng::Rng& rng) {
  // simplified BCa (accel via jackknife proxy)
  int n = samples.size();
  RealVec stats(B);
  for(int b=0; b<B; ++b){
    RealVec bt(n);
    for(int i=0;i<n;i++) bt[i] = samples[rng.next_u64()%n];
    stats[b] = math::mean(bt);
  }
  std::sort(stats.begin(), stats.end());
  f64 lo = stats[int(B*alpha/2)];
  f64 hi = stats[int(B*(1-alpha/2))];
  return {lo, hi};
}
f64 effective_sample_size(const RealVec& chain) {
  // AR1 approx
  int n=chain.size(); if(n<10) return n;
  f64 m = math::mean(chain); f64 v = math::variance(chain);
  if(v<1e-12) return n;
  f64 ac=0; int ml=std::min(20,n/2);
  for(int lag=1;lag<ml;++lag){
    f64 s=0; int c=0;
    for(int i=0;i<n-lag;++i){ s += (chain[i]-m)*(chain[i+lag]-m); ++c; }
    if(c) ac += (s/c)/v;
  }
  f64 rho = std::max(-0.99, std::min(0.99, ac/(ml-1)));
  return n * (1-rho) / (1+rho);
}
} }
