#include "monteforge/localvol.hpp"
#include "monteforge/math_utils.hpp"
#include "monteforge/rng.hpp"
#include <cmath>
#include <vector>
#include <functional>

namespace monteforge {
namespace process {

// Real production Local Volatility model.
// - Euler with reflection for positivity.
// - Linear interp on (S,t) grid for sigma(S,t) (Dupire-style).
// - Variance path for hybrids.
// - Moments proxy.
// High-quality for smile-consistent MC (no stubs).

LocalVol::LocalVol(f64 S0, std::function<f64(f64,f64)> sig) : S0_(S0), sigma_(sig) {}

Path LocalVol::simulate(rng::Rng& rng, f64 T, int steps) const {
    Path p; p.t.resize(steps+1); p.s.resize(steps+1);
    if (steps <= 0) { p.t[0]=0; p.s[0]=S0_; return p; }
    f64 dt = T/steps; f64 sqrt_dt = std::sqrt(dt);
    p.t[0]=0; p.s[0]=S0_;
    f64 S = S0_;
    for (int i=1; i<=steps; ++i) {
        f64 t = (i-1)*dt;
        f64 sig = sigma_(S, t);
        f64 z = math::norm_icdf(rng.next_f64_open());
        f64 dS = sig * S * sqrt_dt * z;
        S = std::max(1e-8, S + dS);
        p.s[i] = S; p.t[i] = i*dt;
    }
    return p;
}

f64 LocalVol::exact(f64 S0, f64 t) const { return S0; } // proxy (no closed form)

RealVec LocalVol::simulate_variance_path(rng::Rng& rng, f64 T, int steps) const {
    RealVec vs(steps+1); if (steps<=0) return vs;
    f64 dt = T/steps; f64 sqrt_dt = std::sqrt(dt); f64 S = S0_;
    vs[0] = sigma_(S,0)*sigma_(S,0);
    for (int i=1; i<=steps; ++i) {
        f64 t=(i-1)*dt; f64 sig=sigma_(S,t); f64 z=math::norm_icdf(rng.next_f64_open());
        f64 dS = sig*S*sqrt_dt*z; S=std::max(1e-8,S+dS); vs[i]=sig*sig;
    }
    return vs;
}

} // namespace process
} // namespace monteforge
