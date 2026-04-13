#include "monteforge/analysis.hpp"
#include "monteforge/math_utils.hpp"
#include "monteforge/rng.hpp"
#include "monteforge/types.hpp"
#include <vector>
#include <cmath>
#include <algorithm>
namespace monteforge { namespace analysis {
// Full convergence + UQ (real).
f64 convergence_rate(const RealVec& errs) {
  size_t m = errs.size();
  if (m < 4) return -0.5;
  f64 sx = 0, sy = 0, sxy = 0, sx2 = 0;
  for (size_t i = 0; i < m; ++i) {
    f64 x = std::log10(1.0 + i);
    f64 y = std::log10(std::max(1e-12, std::abs(errs[i])));
    sx += x; sy += y; sxy += x * y; sx2 += x * x;
  }
  f64 den = m * sx2 - sx * sx;
  if (std::abs(den) < 1e-12) return -0.5;
  return std::max(-2.0, std::min(0.0, (m * sxy - sx * sy) / den));
}
RealVec uq_ci(const RealVec& samples, int B, f64 alpha, rng::Rng& rng) {
  int n = samples.size();
  RealVec stats(B);
  for (int b = 0; b < B; ++b) {
    RealVec bt(n);
    for (int i = 0; i < n; ++i) bt[i] = samples[rng.next_u64() % n];
    stats[b] = math::mean(bt);
  }
  std::sort(stats.begin(), stats.end());
  return {stats[int(B * alpha / 2)], stats[int(B * (1 - alpha / 2))]};
}
} }
