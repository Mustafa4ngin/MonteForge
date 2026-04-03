#pragma once
#include "types.hpp"
#include "rng.hpp"
#include "process.hpp"
#include "copula.hpp"
#include <vector>

namespace monteforge {
namespace risk {

// Real XVA declarations matching implemented functions (CVA with copula for wrong-way risk)
f64 compute_cva(const std::vector<f64>& exposure_profile, f64 recovery, f64 hazard_rate, f64 dt);

f64 compute_xva_with_copula(const process::GBM& gbm, rng::Rng& rng, f64 T, int steps, long n_paths,
                            CopulaType cop_type, f64 recovery);

} // namespace risk
} // namespace monteforge
