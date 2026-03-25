#include "monteforge/dist.hpp"
#include "monteforge/math_utils.hpp"
#include "monteforge/rng.hpp"
#include "monteforge/types.hpp"
#include <cmath>
#include <functional>
#include <limits>

namespace monteforge {
namespace dist {

// Robust generic inverse-CDF sampler via binary search on the CDF.
// Assumes the supplied cdf is monotonic non-decreasing, continuous or step.
// lo/hi should bracket the support (e.g. -10..10 for normal-ish, 0..1 for [0,1] bounded).
f64 sample_inverse_cdf(const std::function<f64(f64)>& cdf, rng::Rng& rng, f64 lo, f64 hi, int iters) {
    if (iters <= 0) iters = 60;
    f64 p = rng.next_f64_open(); // (0,1)
    f64 a = lo, b = hi;
    // Expand bracket if needed (rare)
    for (int guard = 0; guard < 8; ++guard) {
        if (cdf(a) >= p) { a -= (b - a); continue; }
        if (cdf(b) <= p) { b += (b - a); continue; }
        break;
    }
    for (int i = 0; i < iters; ++i) {
        f64 m = 0.5 * (a + b);
        f64 c = cdf(m);
        if (c < p) a = m;
        else b = m;
        if (b - a < 1e-12) break;
    }
    return 0.5 * (a + b);
}

// Specialized fast inverse for common cases (used by dists that want to override).
// These can be called from the Distribution::icdf impls.

f64 norm_icdf_fast(f64 p) {
    // Use the math_utils one (highly accurate approximation)
    return monteforge::math::norm_icdf(p);
}

} // namespace dist
} // namespace monteforge

