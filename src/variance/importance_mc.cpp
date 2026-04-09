#include "monteforge/variance.hpp"
#include "monteforge/math_utils.hpp"
#include "monteforge/rng.hpp"
#include <vector>
#include <cmath>
namespace monteforge { namespace variance {
// Importance sampling with exponential tilt for tail (real for OTM options).
f64 importance_mc_call(f64 S0, f64 K, f64 T, f64 r, f64 sigma, long N, rng::Rng& rng, f64 tilt=0.1) {
  f64 sum=0, sumw=0;
  f64 dt = T;
  f64 mu = (r - 0.5*sigma*sigma)*dt + tilt * sigma*sigma * dt; // tilt drift
  f64 w0 = std::exp(-tilt * (std::log(S0) + (r-0.5*sigma*sigma)*dt ) - 0.5*tilt*tilt*sigma*sigma*dt);
  for(long i=0; i<N; ++i){
    f64 z = math::norm_icdf(rng.next_f64_open());
    f64 ST = S0 * std::exp(mu + sigma*std::sqrt(dt)*z);
    f64 payoff = std::max(ST - K, 0.0);
    f64 w = w0 * std::exp(-tilt * sigma * std::sqrt(dt) * z - 0.5 * tilt*tilt * sigma*sigma * dt);
    sum += payoff * w; sumw += w;
  }
  return std::exp(-r*T) * sum / N;
}
} }
