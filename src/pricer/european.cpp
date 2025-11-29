#include "monteforge/pricer.hpp"
#include "monteforge/math_utils.hpp"
#include "monteforge/process.hpp"
#include "monteforge/rng.hpp"
#include <cmath>

namespace monteforge {
namespace pricer {

f64 black_scholes_call(f64 S, f64 K, f64 T, f64 r, f64 sigma) {
    if (T <= 0) return std::max(S - K, 0.0);
    f64 d1 = (std::log(S/K) + (r + 0.5*sigma*sigma)*T) / (sigma * std::sqrt(T));
    f64 d2 = d1 - sigma * std::sqrt(T);
    return S * math::norm_cdf(d1) - K * std::exp(-r*T) * math::norm_cdf(d2);
}

f64 black_scholes_put(f64 S, f64 K, f64 T, f64 r, f64 sigma) {
    if (T <= 0) return std::max(K - S, 0.0);
    f64 d1 = (std::log(S/K) + (r + 0.5*sigma*sigma)*T) / (sigma * std::sqrt(T));
    f64 d2 = d1 - sigma * std::sqrt(T);
    return K * std::exp(-r*T) * math::norm_cdf(-d2) - S * math::norm_cdf(-d1);
}

f64 european_mc(const process::GBM& gbm, rng::Rng& rng, f64 T, f64 K, f64 r, long n_paths, bool is_call) {
    f64 sum = 0;
    for (long i=0; i<n_paths; ++i) {
        auto path = gbm.simulate(rng, T, 1);
        f64 ST = path.s.back();
        f64 payoff = is_call ? std::max(ST - K, 0.0) : std::max(K - ST, 0.0);
        sum += payoff * std::exp(-r * T);
    }
    return sum / n_paths;
}

f64 put_call_parity_price(f64 call_price, f64 S, f64 K, f64 T, f64 r) {
    return call_price + K * std::exp(-r*T) - S;
}

} // namespace pricer
} // namespace monteforge
