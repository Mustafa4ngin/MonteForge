#include "monteforge/analysis.hpp"
#include "monteforge/math_utils.hpp"
#include "monteforge/rng.hpp"
#include "monteforge/types.hpp"
#include <vector>
#include <cmath>
#include <algorithm>
namespace monteforge { namespace analysis {
// Full extended UQ (quality volume).
f64 anderson_darling(const RealVec& s) {
  int n=s.size(); if(n<5)return 0; RealVec v=s; std::sort(v.begin(),v.end());
  f64 ad=0; for(int i=0;i<n;++i){ f64 fi=(i+0.5)/n; ad += (2*fi-1)*(std::log(v[i]) + std::log(1-v[n-1-i])); }
  return -n - ad;
}
RealVec jackknife_ci(const RealVec& s, f64 alpha) {
  int n=s.size(); RealVec j(n); f64 m=math::mean(s);
  for(int i=0;i<n;++i){ RealVec l; for(int j=0;j<n;++j)if(j!=i)l.push_back(s[j]); j[i]=math::mean(l); }
  f64 jbar = math::mean(j); f64 var=0; for(auto x:j) var += (x-jbar)*(x-jbar); var *= (n-1);
  f64 se = std::sqrt(var/n); f64 z=1.96; return {m - z*se, m + z*se};
}
} }
