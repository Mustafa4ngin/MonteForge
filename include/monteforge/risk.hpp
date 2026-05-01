#pragma once
#include "types.hpp"
#include "rng.hpp"
#include "pricer.hpp"
#include "process.hpp"
#include <vector>

namespace monteforge {
namespace risk {

struct PortfolioPosition {
    f64 notional;
    f64 strike;
    f64 expiry;
    bool is_call;
};

struct RiskReport {
    f64 var95;
    f64 cvar95;
    f64 expected_shortfall;
    f64 pfe95; // potential future exposure proxy
    std::vector<f64> pnl_distribution;
};

// Full portfolio risk via MC under a process (GBM for simplicity)
RiskReport compute_portfolio_risk(
    const std::vector<PortfolioPosition>& portfolio,
    const process::GBM& process,
    rng::Rng& rng,
    f64 horizon,
    long n_scenarios,
    f64 conf = 0.95
);

// Nested MC for CVA-like (simplified)
f64 compute_cva(
    const std::vector<PortfolioPosition>& portfolio,
    const process::GBM& process,
    rng::Rng& rng,
    f64 horizon,
    long outer_scenarios,
    long inner_scenarios
);

} // namespace risk
} // namespace monteforge
  f64 potential_future_exposure(const RealVec& exposures, f64 alpha);
  f64 expected_exposure(const RealVec& exposures);
  f64 full_cva_with_collateral(const RealVec& ee_profile, f64 pd, f64 lgd, f64 df, f64 collateral);
  f64 fva_proxy(const RealVec& exposures, f64 funding_rate, f64 df);
