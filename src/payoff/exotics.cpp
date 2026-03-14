#include "monteforge/payoffs.hpp"
#include "monteforge/math_utils.hpp"
#include <algorithm>
#include <cmath>
#include <numeric>

namespace monteforge {
namespace payoff {

f64 european(f64 S, f64 K, bool call) {
    return call ? std::max(S-K,0.0) : std::max(K-S,0.0);
}

f64 asian_arithmetic(const std::vector<f64>& path, f64 K, bool call) {
    if (path.empty()) return 0;
    f64 avg = std::accumulate(path.begin(), path.end(), 0.0) / path.size();
    return call ? std::max(avg - K, 0.0) : std::max(K - avg, 0.0);
}

f64 asian_geometric(const std::vector<f64>& path, f64 K, bool call) {
    if (path.empty()) return 0;
    f64 g = 0;
    for (f64 v : path) g += std::log(std::max(1e-300, v));
    f64 avg = std::exp(g / path.size());
    return call ? std::max(avg - K, 0.0) : std::max(K - avg, 0.0);
}

f64 barrier_up_out(f64 S, f64 K, f64 H, bool call) {
    if (S >= H) return 0;
    return call ? std::max(S - K, 0.0) : std::max(K - S, 0.0);
}

f64 barrier_down_in(f64 S, f64 K, f64 H, bool call) {
    if (S > H) return 0; // simplified
    return european(S, K, call);
}

f64 lookback_fixed_strike(const std::vector<f64>& path, f64 K, bool call) {
    if (path.empty()) return 0;
    f64 m = *std::min_element(path.begin(), path.end());
    f64 M = *std::max_element(path.begin(), path.end());
    return call ? std::max(M - K, 0.0) : std::max(K - m, 0.0);
}

f64 lookback_floating_strike(const std::vector<f64>& path, bool call) {
    if (path.empty()) return 0;
    f64 m = *std::min_element(path.begin(), path.end());
    f64 M = *std::max_element(path.begin(), path.end());
    f64 S = path.back();
    return call ? std::max(S - m, 0.0) : std::max(M - S, 0.0);
}

f64 chooser(f64 S, f64 K, f64 t1, f64 T, f64 r, f64 sigma) {
    // Simplified chooser price (call on call/put)
    f64 d1 = (std::log(S/K) + (r + 0.5*sigma*sigma)*T) / (sigma*std::sqrt(T));
    f64 d2 = d1 - sigma*std::sqrt(T);
    f64 c = S * math::norm_cdf(d1) - K * std::exp(-r*T) * math::norm_cdf(d2);
    return c; // approx
}

f64 compound_call_on_call(f64 S, f64 K1, f64 K2, f64 t1, f64 T) {
    // Very simplified
    return std::max(S - K1 - K2 * std::exp(-0.05*(T-t1)), 0.0) * 0.5;
}

f64 binary_cash_or_nothing(f64 S, f64 K, f64 cash, bool call) {
    return (call ? (S > K) : (S < K)) ? cash : 0;
}

f64 binary_asset_or_nothing(f64 S, f64 K, bool call) {
    return (call ? (S > K) : (S < K)) ? S : 0;
}

f64 power_call(f64 S, f64 K, f64 power) {
    return std::max(std::pow(S, power) - std::pow(K, power), 0.0);
}

f64 gap_call(f64 S, f64 K1, f64 K2, bool call) {
    f64 po = call ? std::max(S - K1, 0.0) : std::max(K1 - S, 0.0);
    return po * (S > K2 ? 1 : 0);
}

} // namespace payoff
} // namespace monteforge
