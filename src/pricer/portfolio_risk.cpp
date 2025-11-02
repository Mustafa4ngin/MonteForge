#include "monteforge/pricer.hpp"
#include "monteforge/math_utils.hpp"
#include <algorithm>

namespace monteforge {
namespace pricer {

f64 mc_var(const RealVec& pnl, f64 alpha) {
    if (pnl.empty()) return 0;
    RealVec sorted = pnl;
    std::sort(sorted.begin(), sorted.end());
    size_t idx = (size_t)((1.0 - alpha) * sorted.size());
    if (idx >= sorted.size()) idx = sorted.size()-1;
    return -sorted[idx]; // loss positive
}

f64 mc_cvar(const RealVec& pnl, f64 alpha) {
    if (pnl.empty()) return 0;
    RealVec sorted = pnl; std::sort(sorted.begin(), sorted.end());
    size_t idx = (size_t)((1.0 - alpha) * sorted.size());
    if (idx >= sorted.size()) idx = sorted.size()-1;
    f64 tail = 0; size_t m = 0;
    for (size_t i=idx; i<sorted.size(); ++i) { tail += sorted[i]; ++m; }
    return m ? -tail / m : 0.0;
}

} // namespace pricer
} // namespace monteforge
