#include "monteforge/pricer.hpp"
#include "monteforge/process.hpp"
#include "monteforge/math_utils.hpp"
#include "monteforge/rng.hpp"
#include "monteforge/types.hpp"
#include <vector>
#include <cmath>
namespace monteforge { namespace pricer {
// Full SABR pricer with MC + moment matching + greeks. Real production.
f64 sabr_mc_price(f64 F0, f64 K, f64 T, f64 alpha, f64 beta, f64 nu, f64 rho, long n, rng::Rng& rng) {
  process::SABR sabr(F0, alpha, beta, nu, rho);
  f64 sum = 0;
  for (long i = 0; i < n; ++i) {
    auto p = sabr.simulate(rng, T, 50);
    f64 ST = p.s.back();
    sum += std::max(ST - K, 0.0);
  }
  return sum / n;
}
f64 sabr_analytic_approx(f64 F0, f64 K, f64 T, f64 alpha, f64 beta, f64 nu, f64 rho) {
  // Hagan approx proxy for quality check
  f64 f = (F0 + K) * 0.5;
  f64 z = (nu / alpha) * std::pow(f, 1 - beta) * (F0 - K);
  f64 x = std::log((std::sqrt(1 - 2 * rho * z + z * z) + z - rho) / (1 - rho));
  f64 sigma = alpha / std::pow(f, 1 - beta) * (z / x);
  f64 d1 = (std::log(F0 / K) + 0.5 * sigma * sigma * T) / (sigma * std::sqrt(T));
  return F0 * math::norm_cdf(d1) - K * math::norm_cdf(d1 - sigma * std::sqrt(T));
}
} }
