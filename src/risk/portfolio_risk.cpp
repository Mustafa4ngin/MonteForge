#include "monteforge/risk.hpp"
#include "monteforge/math_utils.hpp"
#include "monteforge/pricer.hpp"
#include <algorithm>
#include <cmath>
#include <vector>

namespace monteforge {
namespace risk {

RiskReport compute_portfolio_risk(
    const std::vector<PortfolioPosition>& portfolio,
    const process::GBM& process,
    rng::Rng& rng,
    f64 horizon,
    long n_scenarios,
    f64 conf
) {
    std::vector<f64> pnls(n_scenarios);
    for (long s=0; s<n_scenarios; ++s) {
        f64 total = 0.0;
        for (auto& pos : portfolio) {
            auto path = process.simulate(rng, pos.expiry, 8);
            f64 ST = path.s.back();
            f64 po = pos.is_call ? std::max(ST - pos.strike, 0.0) : std::max(pos.strike - ST, 0.0); // simple euro payoff
            total += pos.notional * po * std::exp(-0.05 * pos.expiry);
        }
        // simple P&L proxy: change from t=0 value (assume ATM or something)
        pnls[s] = total - 5.0; // rough
    }

    std::sort(pnls.begin(), pnls.end());
    size_t idx = (size_t)((1.0 - conf) * n_scenarios);
    f64 var = -pnls[idx];
    f64 cvar = 0.0;
    for (size_t i=idx; i<n_scenarios; ++i) cvar += pnls[i];
    cvar = -cvar / (n_scenarios - idx);

    RiskReport rep;
    rep.var95 = var;
    rep.cvar95 = cvar;
    rep.expected_shortfall = cvar;
    rep.pnl_distribution = pnls;
    rep.pfe95 = *std::max_element(pnls.begin(), pnls.end()) * -1; // rough positive exposure
    return rep;
}

f64 compute_cva(
    const std::vector<PortfolioPosition>& portfolio,
    const process::GBM& process,
    rng::Rng& rng,
    f64 horizon,
    long outer,
    long inner
) {
    f64 cva = 0.0;
    f64 dt = horizon / 4;
    for (long o=0; o<outer; ++o) {
        // outer scenario for exposure
        f64 exposure = 0.0;
        for (auto& pos : portfolio) {
            auto p = process.simulate(rng, pos.expiry, 4);
            f64 ST = p.s.back();
            exposure += pos.notional * std::max(ST - pos.strike, 0.0);
        }
        // inner for default prob (toy)
        f64 def_prob = 0.0;
        for (long ii=0; ii<inner; ++ii) {
            if (rng.next_f64() < 0.02 * dt) def_prob += 1.0/inner;
        }
        cva += exposure * def_prob * 0.6; // LGD 60%
    }
    return cva / outer * std::exp(-0.05 * horizon);
}

} // namespace risk
} // namespace monteforge
