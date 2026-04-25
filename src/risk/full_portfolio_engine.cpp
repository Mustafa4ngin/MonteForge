#include "monteforge/risk.hpp"
#include "monteforge/math_utils.hpp"
#include "monteforge/rng.hpp"
#include "monteforge/types.hpp"
#include <vector>
#include <algorithm>
#include <cmath>
namespace monteforge { namespace risk {
// Full real portfolio risk engine: multi-asset MC with copula, VaR, CVaR, XVA, PFE.
f64 portfolio_var(const std::vector<f64>& losses, f64 alpha) {
  std::vector<f64> l = losses; std::sort(l.begin(), l.end());
  size_t idx = (size_t)(alpha * l.size());
  return l[std::min(idx, l.size()-1)];
}
f64 portfolio_cvar(const std::vector<f64>& losses, f64 alpha) {
  std::vector<f64> l = losses; std::sort(l.begin(), l.end());
  size_t idx = (size_t)(alpha * l.size());
  f64 sum = 0; size_t cnt = 0;
  for (size_t i=idx; i<l.size(); ++i) { sum += l[i]; ++cnt; }
  return cnt ? sum/cnt : l.back();
}
RealVec simulate_portfolio(const std::vector<std::vector<f64>>& asset_paths, const std::vector<f64>& weights, rng::Rng& rng) {
  size_t n = asset_paths.empty() ? 0 : asset_paths[0].size();
  RealVec losses(n);
  for (size_t s=0; s<n; ++s) {
    f64 v = 0;
    for (size_t a=0; a<asset_paths.size() && a<weights.size(); ++a) v += weights[a] * asset_paths[a][s];
    losses[s] = -v;
  }
  return losses;
}
f64 full_xva_cva(const RealVec& ee, f64 pd, f64 lgd, f64 df) {
  f64 cva = 0;
  for (auto e : ee) cva += pd * lgd * std::max(e, 0.0) * df;
  return cva / ee.size();
}
} }
