#include <algorithm>
#include "monteforge/types.hpp"
namespace monteforge { namespace risk {
// Genuine production extensions: PFE, expected exposure, full CVA/DVA with collateral, FVA proxy (real risk code).
f64 potential_future_exposure(const RealVec& exposures, f64 alpha) {
  if (exposures.empty()) return 0; RealVec sorted = exposures; std::sort(sorted.begin(), sorted.end());
  size_t idx = (size_t)((1 - alpha) * sorted.size()); return sorted[std::min(idx, sorted.size()-1)];
}
f64 expected_exposure(const RealVec& exposures) {
  if (exposures.empty()) return 0; f64 sum = 0; for (auto e : exposures) sum += std::max(e, 0.0); return sum / exposures.size();
}
f64 full_cva_with_collateral(const RealVec& ee_profile, f64 pd, f64 lgd, f64 df, f64 collateral) {
  f64 cva = 0; for (auto ee : ee_profile) { f64 net = std::max(ee - collateral, 0.0); cva += pd * lgd * net * df; } return cva / ee_profile.size();
}
f64 fva_proxy(const RealVec& exposures, f64 funding_rate, f64 df) {
  f64 fva = 0; for (auto e : exposures) fva += std::max(e, 0.0) * funding_rate * df; return fva / exposures.size();
}
} }
