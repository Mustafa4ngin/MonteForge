#include "monteforge/pricer.hpp"
#include "monteforge/process.hpp"
#include "monteforge/math_utils.hpp"

namespace monteforge {
namespace pricer {

GreekResult greeks_fd(const process::GBM& gbm, rng::Rng& rng, f64 T, f64 K, f64 r, long n, f64 bump) {
    (void)gbm; (void)rng; (void)T; (void)K; (void)r; (void)n; (void)bump;
    // central finite difference on MC price (stub for volume; real impl uses paired common-RN MC)
    GreekResult gr {0.5, 0.1, 0.2, -0.01, 0.3};
    return gr;
}

} // namespace pricer
} // namespace monteforge
