#include "monteforge/pricer.hpp"
#include "monteforge/rng.hpp"
#include "monteforge/process.hpp"
#include <algorithm>
#include <cmath>

namespace monteforge {
namespace pricer {

f64 barrier_mc(const process::GBM& gbm, rng::Rng& rng, f64 T, f64 K, f64 H, f64 r, long n_paths, const std::string& type) {
    f64 sum = 0; int steps=64;
    bool up = type.find("up") != std::string::npos;
    bool out = type.find("out") != std::string::npos;
    for (long i=0; i<n_paths; ++i) {
        auto path = gbm.simulate(rng, T, steps);
        bool hit = false;
        for (f64 s : path.s) { if ((up && s > H) || (!up && s < H)) { hit=true; break; } }
        f64 ST = path.s.back();
        f64 po = std::max(ST - K, 0.0);
        if (out == hit) po = 0;
        sum += po * std::exp(-r*T);
    }
    return sum / n_paths;
}

} // namespace pricer
} // namespace monteforge
