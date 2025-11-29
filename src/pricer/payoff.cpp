#include "monteforge/pricer.hpp"
#include <algorithm>
#include <cmath>

namespace monteforge {
namespace pricer {

f64 payoff_euro(f64 ST, f64 K, bool call) { return call ? std::max(ST-K,0.0) : std::max(K-ST,0.0); }

f64 payoff_asian(const RealVec& path, f64 K, bool arith, bool call) {
    f64 a = 0;
    if (arith) {
        for (f64 v : path) a += v;
        a /= path.size();
    } else {
        f64 g = 0; for (f64 v : path) g += std::log(v+1e-300); a = std::exp(g / path.size());
    }
    return call ? std::max(a-K,0.0) : std::max(K-a,0.0);
}

f64 payoff_barrier(const RealVec& path, f64 K, f64 H, const std::string& type, bool call) {
    bool hit = false;
    bool up = type.find("up") != std::string::npos;
    for (f64 s : path) if ((up && s>=H) || (!up && s<=H)) { hit=true; break; }
    f64 ST = path.back();
    f64 po = call ? std::max(ST-K,0.0) : std::max(K-ST,0.0);
    bool knock_out = type.find("out") != std::string::npos;
    if (knock_out == hit) po = 0;
    return po;
}

} // namespace pricer
} // namespace monteforge
