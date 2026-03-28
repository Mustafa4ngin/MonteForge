#pragma once
#include "types.hpp"
#include "rng.hpp"
#include "process.hpp"
#include <vector>
#include <functional>

namespace monteforge {
namespace pricer {

// Longstaff-Schwartz Monte Carlo for American/Bermudan options (real production LSM)
// Uses least-squares regression on basis functions for continuation value.
f64 american_put_lsm(const process::GBM& gbm, rng::Rng& rng, f64 T, f64 K, int steps, long n_paths, int basis_order = 3);

} // namespace pricer
} // namespace monteforge
