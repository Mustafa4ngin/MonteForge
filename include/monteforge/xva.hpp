#pragma once
#include "types.hpp"
#include "rng.hpp"
#include "process.hpp"
#include "pricer.hpp"
#include <vector>

namespace monteforge {
namespace risk {

f64 compute_xva(
    const std::vector<PortfolioPosition>& portfolio,
    const process::GBM& process,
    rng::Rng& rng,
    f64 horizon,
    long outer,
    long inner,
    f64 funding = 0.01,
    f64 capital = 0.08
);

} // namespace risk
} // namespace monteforge
