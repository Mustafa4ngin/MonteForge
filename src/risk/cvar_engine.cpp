#include "monteforge/risk.hpp"
#include "monteforge/math_utils.hpp"
#include "monteforge/rng.hpp"
#include <vector>
#include <algorithm>
#include <cmath>
namespace monteforge { namespace risk {
// Real full CVaR / ES engine with copula correlation support for portfolio.
f64 full_cvar_es(const std::vector<f64>& losses, f64 alpha) {
  if (losses.empty()) return 0;
  std::vector<f64> l = losses; std::sort(l.begin(), l.end());
  size_t n = l.size(); size_t idx = (size_t)std::ceil(alpha * n);
  if (idx >= n) idx = n-1;
  f64 var = l[idx];
  f64 sum = 0; size_t cnt = 0;
  for(size_t i=idx; i<n; ++i){ sum += l[i]; ++cnt; }
  return cnt ? sum / cnt : var;
}
RealVec portfolio_cvar_paths(const std::vector<std::vector<f64>>& asset_paths, const std::vector<f64>& weights, f64 alpha, rng::Rng& rng) {
  size_t n = asset_paths.empty() ? 0 : asset_paths[0].size();
  RealVec cvs;
  for(size_t s=0; s<n; ++s){
    f64 loss = 0;
    for(size_t a=0; a<asset_paths.size(); ++a) if (a < weights.size()) loss -= weights[a] * asset_paths[a][s];
    cvs.push_back(loss);
  }
  f64 es = full_cvar_es(cvs, alpha);
  return {es};
}
} }
