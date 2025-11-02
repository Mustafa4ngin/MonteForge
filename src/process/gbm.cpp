#include "monteforge/process.hpp"
#include "monteforge/math_utils.hpp"
#include <cmath>

namespace monteforge {
namespace process {

Path GBM::simulate(rng::Rng& rng, f64 T, int steps) const {
    Path p; p.t.resize(steps+1); p.s.resize(steps+1);
    f64 dt = T / steps;
    p.t[0] = 0; p.s[0] = S0_;
    f64 drift = (mu_ - 0.5 * sigma_*sigma_) * dt;
    f64 vol = sigma_ * std::sqrt(dt);
    for (int i=1; i<=steps; ++i) {
        f64 z = math::norm_icdf(rng.next_f64_open()); // use icdf for better low discrepancy compatibility sometimes
        // or simply z = Normal(0,1).sample but we avoid extra dep
        p.t[i] = i * dt;
        p.s[i] = p.s[i-1] * std::exp( drift + vol * z );
    }
    return p;
}

f64 GBM::exact(f64 /*S0*/, f64 t) const {
    return S0_ * std::exp(mu_ * t);
}

} // namespace process
} // namespace monteforge
