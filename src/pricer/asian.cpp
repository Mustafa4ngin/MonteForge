#include "monteforge/pricer.hpp"
#include "monteforge/process.hpp"
#include "monteforge/rng.hpp"
#include <algorithm>
#include <numeric>
#include <cmath>

namespace monteforge {
namespace pricer {

f64 asian_mc(const process::GBM& gbm, rng::Rng& rng, f64 T, f64 K, f64 r, long n_paths, bool arithmetic, bool is_call) {
    f64 sum = 0;
    int steps = 32;
    for (long i=0; i<n_paths; ++i) {
        auto path = gbm.simulate(rng, T, steps);
        f64 avg = 0;
        if (arithmetic) {
            avg = std::accumulate(path.s.begin(), path.s.end(), 0.0) / path.s.size();
        } else {
            double g = 0; for (f64 v : path.s) g += std::log(v); avg = std::exp(g / path.s.size());
        }
        f64 po = is_call ? std::max(avg - K, 0.0) : std::max(K - avg, 0.0);
        sum += po * std::exp(-r*T);
    }
    return sum / n_paths;
}

} // namespace pricer
} // namespace monteforge
