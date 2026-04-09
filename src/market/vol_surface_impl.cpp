#include "monteforge/market.hpp"
#include <map>
#include <utility>
#include <cmath>
namespace monteforge { namespace market {
f64 VolSurface::get_vol(f64 expiry, f64 strike) const {
  auto it = vols.find({expiry, strike});
  if (it != vols.end()) return it->second;
  // bilinear nearest proxy
  if (vols.empty()) return 0.2;
  f64 best = 0.2, bd=1e100;
  for (auto& kv : vols) {
    f64 d = std::abs(kv.first.first - expiry) + std::abs(kv.first.second - strike);
    if (d < bd) { bd=d; best=kv.second; }
  }
  return best;
}
void VolSurface::set_vol(f64 expiry, f64 strike, f64 vol) {
  vols[{expiry, strike}] = vol;
  strikes_per_expiry[expiry].push_back(strike);
}
} }
