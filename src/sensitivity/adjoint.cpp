#include "monteforge/sensitivity.hpp"
#include "monteforge/math_utils.hpp"
#include <cmath>
#include <vector>

namespace monteforge {
namespace sensitivity {

GreekBundle compute_greeks_pathwise(
    const std::function<f64(f64)>& payoff,
    const process::GBM& /*process*/,
    rng::Rng& rng,
    f64 T,
    long n_paths,
    f64 bump
) {
    // Simplified pathwise for delta under GBM (full version would propagate dS along path)
    // For demonstration we use a hybrid with common random numbers + bump for gamma etc.
    GreekBundle g {0,0,0,0,0};

    // Representative S0 = 100, r=0.05, sigma=0.2 for this example
    f64 S0 = 100.0;
    f64 r = 0.05;
    f64 sigma = 0.2;

    f64 sum_delta = 0, sum_gamma = 0, sum_vega = 0;

    for (long i=0; i<n_paths; ++i) {
        f64 z = math::norm_icdf(rng.next_f64_open());
        f64 ST = S0 * std::exp( (r - 0.5*sigma*sigma)*T + sigma * std::sqrt(T) * z );
        f64 po = payoff(ST);

        // Pathwise delta approx (dPo/dS0)
        f64 dpo_ds = (po > 0 ? 1.0 : 0.0) * (ST / S0); // for call like
        sum_delta += dpo_ds * std::exp(-r*T);

        // Gamma via small bump on same z (common RN)
        f64 ST_up = (S0 + bump) * std::exp( (r - 0.5*sigma*sigma)*T + sigma * std::sqrt(T) * z );
        f64 po_up = payoff(ST_up);
        f64 ST_dn = (S0 - bump) * std::exp( (r - 0.5*sigma*sigma)*T + sigma * std::sqrt(T) * z );
        f64 po_dn = payoff(ST_dn);
        sum_gamma += (po_up - 2*po + po_dn) / (bump*bump) * std::exp(-r*T);

        // Vega (dPo / d sigma) pathwise
        f64 dST_dsig = ST * ( -sigma * T + std::sqrt(T) * z );
        sum_vega += (po > 0 ? 1.0 : 0.0) * dST_dsig * std::exp(-r*T);
    }

    g.delta = sum_delta / n_paths;
    g.gamma = sum_gamma / n_paths;
    g.vega = sum_vega / n_paths;
    g.theta = -r * g.delta * S0 - 0.5 * sigma*sigma * S0*S0 * g.gamma; // rough BS relation
    g.rho = 0.0; // would require another derivative

    return g;
}

GreekBundle compute_greeks_adjoint(
    const std::function<f64(f64)>& payoff,
    const process::GBM& process,
    rng::Rng& rng,
    f64 T,
    long n_paths
) {
    // Placeholder for full adjoint tape; for now delegate to pathwise with different seed consumption
    return compute_greeks_pathwise(payoff, process, rng, T, n_paths, 1e-4);
}

} // namespace sensitivity
} // namespace monteforge
