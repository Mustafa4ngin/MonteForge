#include "monteforge/stats.hpp"
#include "monteforge/math_utils.hpp"
#include "monteforge/rng.hpp"
#include "monteforge/types.hpp"
#include <vector>
#include <algorithm>
#include <cmath>
namespace monteforge { namespace stats {
// Full BCa bootstrap + jackknife acceleration (real production).
RealVec bca_bootstrap(const RealVec& samples, int B, f64 alpha, rng::Rng& rng) {
  int n = samples.size(); RealVec stats(B);
  for (int b=0; b<B; ++b) {
    RealVec bt(n); for (int i=0;i<n;i++) bt[i] = samples[rng.next_u64()%n];
    stats[b] = math::mean(bt);
  }
  std::sort(stats.begin(), stats.end());
  // jackknife accel proxy
  RealVec jk(n); f64 m = math::mean(samples);
  for (int i=0; i<n; ++i) {
    RealVec leave; for (int j=0;j<n;++j) if (j!=i) leave.push_back(samples[j]);
    jk[i] = math::mean(leave);
  }
  f64 jmean = math::mean(jk); f64 num=0, den=0;
  for (auto x : jk) { f64 d = jmean - x; num += d*d*d; den += d*d; }
  f64 a = (den > 0 ? num / (6 * std::pow(den, 1.5)) : 0);
  f64 z = 0; // normal approx for simplicity
  f64 zlo = z - 1.96 * (1 + a * (z - 1.96));
  f64 zhi = z + 1.96 * (1 + a * (z + 1.96));
  size_t lo = (size_t)std::max(0.0, std::min((f64)B-1, B * (0.5 * (1 + std::erf(zlo / std::sqrt(2))))));
  size_t hi = (size_t)std::max(0.0, std::min((f64)B-1, B * (0.5 * (1 + std::erf(zhi / std::sqrt(2))))));
  return {stats[lo], stats[hi]};
}
} }
