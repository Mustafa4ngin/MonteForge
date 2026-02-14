#include "monteforge/risk.hpp"
#include "monteforge/math_utils.hpp"
#include <cmath>

namespace monteforge {
namespace risk {

f64 compute_xva(
    const std::vector<PortfolioPosition>& portfolio,
    const process::GBM& process,
    rng::Rng& rng,
    f64 horizon,
    long outer,
    long inner,
    f64 funding,
    f64 capital
) {
    f64 xva = 0.0;
    for (long o = 0; o < outer; ++o) {
        f64 exposure = 0.0;
        for (auto& pos : portfolio) {
            auto p = process.simulate(rng, pos.expiry, 4);
            f64 ST = p.s.back();
            exposure += pos.notional * std::max(ST - pos.strike, 0.0);
        }
        f64 def = 0.0;
        for (long ii=0; ii<inner; ++ii) if (rng.next_f64() < 0.015) def += 1.0/inner;
        f64 fva = exposure * funding * 0.5 * horizon;
        f64 kva = exposure * capital * 0.1;
        xva += (exposure * def * 0.6 + fva + kva);
    }
    return xva / outer * std::exp(-0.05 * horizon);
}

} // namespace risk
} // namespace monteforge
