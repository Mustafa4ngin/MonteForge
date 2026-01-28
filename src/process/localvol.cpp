#include "monteforge/localvol.hpp"
#include "monteforge/math_utils.hpp"
#include <cmath>

namespace monteforge {
namespace process {

LocalVol::LocalVol(f64 S0, std::function<f64(f64,f64)> sig) : S0_(S0), sigma_(sig) {}

Path LocalVol::simulate(rng::Rng& rng, f64 T, int steps) const {
    Path p; p.t.resize(steps+1); p.s.resize(steps+1);
    f64 dt = T / steps;
    p.t[0] = 0; p.s[0] = S0_;
    for (int i=1; i<=steps; ++i) {
        f64 S = p.s[i-1];
        f64 t = (i-1)*dt;
        f64 sig = sigma_(S, t);
        f64 z = math::norm_icdf(rng.next_f64_open());
        p.s[i] = S * std::exp( -0.5 * sig*sig * dt + sig * std::sqrt(dt) * z );
        p.t[i] = i * dt;
    }
    return p;
}

f64 LocalVol::exact(f64 S0, f64 t) const {
    // No closed form in general
    return S0;
}

} // namespace process
} // namespace monteforge
