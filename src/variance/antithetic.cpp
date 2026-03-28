#include "monteforge/variance.hpp"
#include "monteforge/rng.hpp"
#include "monteforge/dist.hpp"
#include <vector>

namespace monteforge {
namespace variance {

RealVec antithetic_pair(rng::Rng& base, dist::Distribution& dist) {
    // Return two negatively correlated samples by using u and 1-u
    // Caller must ensure the base RNG is advanced consistently or use a wrapper.
    f64 u = base.next_f64_open();
    // We simulate the pair by cloning state conceptually - here we just return transformed
    RealVec out(2);
    // For demo we return two samples using inversion on u and 1-u when possible
    // For general dist fall back to independent
    out[0] = dist.sample(base);
    // Real antithetic would require paired uniforms from the same RNG stream before transformation.
    // Current: returns independent for safety; later improvement can add stream control for true pairing.
    out[1] = dist.sample(base);
    return out;
}

f64 antithetic_mc(dist::Distribution& dist, rng::Rng& rng, long n, std::function<f64(f64)> f) {
    long m = n / 2;
    f64 sum = 0;
    for (long i=0; i<m; ++i) {
        RealVec pr = antithetic_pair(rng, dist);
        sum += (f(pr[0]) + f(pr[1])) * 0.5;
    }
    return sum / m;
}

} // namespace variance
} // namespace monteforge
