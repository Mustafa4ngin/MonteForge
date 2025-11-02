#include "monteforge/pricer.hpp"
#include "monteforge/rng.hpp"
#include "monteforge/process.hpp"
#include <algorithm>
#include <cmath>

namespace monteforge {
namespace pricer {

f64 lookback_mc(const process::GBM& gbm, rng::Rng& rng, f64 T, f64 r, long n_paths, bool is_call) {
    f64 sum=0; int steps=32;
    for (long i=0; i<n_paths; ++i) {
        auto p = gbm.simulate(rng, T, steps);
        f64 m = *std::min_element(p.s.begin(), p.s.end());
        f64 M = *std::max_element(p.s.begin(), p.s.end());
        f64 po = is_call ? (M - p.s[0]) : (p.s[0] - m);
        sum += po * std::exp(-r * T);
    }
    return sum / n_paths;
}

} // namespace pricer
} // namespace monteforge
