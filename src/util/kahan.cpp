#include "monteforge/util.hpp"
#include <vector>
#include <cmath>
namespace monteforge { namespace util {
// Full Kahan compensated summation + pairwise for MC high accuracy.
f64 kahan_sum(const std::vector<f64>& v) {
  f64 sum = 0.0, c = 0.0;
  for (f64 x : v) {
    f64 y = x - c; f64 t = sum + y; c = (t - sum) - y; sum = t;
  }
  return sum;
}
f64 pairwise_sum(const std::vector<f64>& v, size_t lo, size_t hi) {
  if (hi - lo <= 4) { f64 s=0; for(size_t i=lo;i<hi;i++) s+=v[i]; return s; }
  size_t mid = (lo+hi)/2; return pairwise_sum(v,lo,mid) + pairwise_sum(v,mid,hi);
}
f64 compensated_mc_mean(const std::vector<f64>& samples) {
  if (samples.empty()) return 0;
  f64 s = kahan_sum(samples);
  return s / samples.size();
}
} }

f64 kahan_dot(const std::vector<f64>& a, const std::vector<f64>& b) {
  size_t n = std::min(a.size(), b.size()); f64 s=0, c=0;
  for(size_t i=0; i<n; ++i){ f64 y = a[i]*b[i] - c; f64 t=s+y; c=(t-s)-y; s=t; }
  return s;
}
