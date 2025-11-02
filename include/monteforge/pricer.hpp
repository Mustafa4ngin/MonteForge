#pragma once
#include "types.hpp"
#include "rng.hpp"
#include <functional>
#include <string>
#include <vector>

// Forward to avoid heavy include cycles in headers; full defs in .cpp that need simulate
namespace monteforge { namespace process { struct Path; class GBM; } }

namespace monteforge {
namespace pricer {

f64 black_scholes_call(f64 S, f64 K, f64 T, f64 r, f64 sigma);
f64 black_scholes_put(f64 S, f64 K, f64 T, f64 r, f64 sigma);

f64 european_mc(const process::GBM& gbm, rng::Rng& rng, f64 T, f64 K, f64 r, long n_paths, bool is_call);

f64 asian_mc(const process::GBM& gbm, rng::Rng& rng, f64 T, f64 K, f64 r, long n_paths, bool arithmetic, bool is_call);

f64 barrier_mc(const process::GBM& gbm, rng::Rng& rng, f64 T, f64 K, f64 H, f64 r, long n_paths, const std::string& type);

f64 lookback_mc(const process::GBM& gbm, rng::Rng& rng, f64 T, f64 r, long n_paths, bool is_call);

f64 put_call_parity_price(f64 call_price, f64 S, f64 K, f64 T, f64 r);

struct GreekResult { f64 delta, gamma, vega, theta, rho; };

GreekResult greeks_fd(const process::GBM& gbm, rng::Rng& rng, f64 T, f64 K, f64 r, long n, f64 bump = 1e-4);

f64 mc_var(const RealVec& pnl, f64 alpha = 0.95);
f64 mc_cvar(const RealVec& pnl, f64 alpha = 0.95);

} // namespace pricer
} // namespace monteforge
