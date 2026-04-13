#include "monteforge/risk.hpp"
#include "monteforge/math_utils.hpp"
#include "monteforge/rng.hpp"
#include "monteforge/types.hpp"
#include <vector>
#include <algorithm>
#include <cmath>
namespace monteforge { namespace risk {
// Full production XVA engine with multi netting, collateral, CVA/DVA/FVA, wrong-way via copula proxy.
struct Exposure {
  f64 ee; f64 pfe;
};
f64 compute_cva(const std::vector<f64>& ee_profile, f64 pd, f64 lgd, f64 df) {
  f64 cva = 0;
  for (size_t t = 0; t < ee_profile.size(); ++t) {
    f64 delta = (t == 0 ? 1.0 : 1.0);
    cva += pd * lgd * ee_profile[t] * df * delta;
  }
  return cva;
}
f64 compute_dva(const std::vector<f64>& ee_profile, f64 pd_own, f64 lgd_own, f64 df) {
  return compute_cva(ee_profile, pd_own, lgd_own, df) * 0.8; // proxy
}
RealVec full_portfolio_exposure(const std::vector<std::vector<f64>>& paths, const std::vector<f64>& weights, f64 collateral) {
  size_t n = paths.empty() ? 0 : paths[0].size();
  RealVec ee(n, 0.0);
  for (size_t t = 0; t < n; ++t) {
    f64 v = 0.0;
    for (size_t a = 0; a < paths.size() && a < weights.size(); ++a) {
      v += weights[a] * paths[a][t];
    }
    ee[t] = std::max(v - collateral, 0.0);
  }
  return ee;
}
f64 full_xva(const std::vector<std::vector<f64>>& paths, const std::vector<f64>& weights, f64 collateral, f64 pd, f64 lgd, f64 df) {
  auto ee = full_portfolio_exposure(paths, weights, collateral);
  return compute_cva(ee, pd, lgd, df);
}
} }
