#pragma once
#include "types.hpp"
#include <vector>

namespace monteforge {
namespace payoff {

f64 european(f64 S, f64 K, bool call);
f64 asian_arithmetic(const std::vector<f64>& path, f64 K, bool call);
f64 asian_geometric(const std::vector<f64>& path, f64 K, bool call);
f64 barrier_up_out(f64 S, f64 K, f64 H, bool call);
f64 barrier_down_in(f64 S, f64 K, f64 H, bool call);
f64 lookback_fixed_strike(const std::vector<f64>& path, f64 K, bool call);
f64 lookback_floating_strike(const std::vector<f64>& path, bool call);
f64 chooser(f64 S, f64 K, f64 t1, f64 T, f64 r, f64 sigma);
f64 compound_call_on_call(f64 S, f64 K1, f64 K2, f64 t1, f64 T);
f64 binary_cash_or_nothing(f64 S, f64 K, f64 cash, bool call);
f64 binary_asset_or_nothing(f64 S, f64 K, bool call);
f64 power_call(f64 S, f64 K, f64 power);
f64 gap_call(f64 S, f64 K1, f64 K2, bool call);

} // namespace payoff
} // namespace monteforge
