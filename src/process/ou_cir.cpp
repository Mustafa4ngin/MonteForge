#include "monteforge/process.hpp"
#include "monteforge/math_utils.hpp"
#include <cmath>

namespace monteforge {
namespace process {

Path simulate_ou(f64 x0, f64 theta, f64 kappa, f64 sigma, rng::Rng& rng, f64 T, int steps) {
    Path p; p.t.resize(steps+1); p.s.resize(steps+1);
    f64 dt = T/steps; p.t[0]=0; p.s[0]=x0;
    for (int i=1; i<=steps; ++i) {
        f64 z = math::norm_icdf(rng.next_f64_open());
        p.s[i] = p.s[i-1] + kappa*(theta - p.s[i-1])*dt + sigma*std::sqrt(dt)*z;
        p.t[i] = i*dt;
    }
    return p;
}

} // namespace process
} // namespace monteforge
