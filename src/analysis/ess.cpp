#include "monteforge/analysis.hpp"
#include "monteforge/math_utils.hpp"
#include <cmath>

namespace monteforge {
namespace analysis {

f64 effective_sample_size(const RealVec& chain) {
    if (chain.size() < 10) return (f64)chain.size();
    f64 m = math::mean(chain);
    f64 ac = 0, var = 0;
    for (size_t i=1; i<chain.size(); ++i) {
        f64 d0 = chain[i-1]-m, d1=chain[i]-m;
        ac += d0*d1; var += d0*d0;
    }
    f64 rho = ac / (var + 1e-12);
    if (rho <= 0 || rho >= 0.99) return (f64)chain.size();
    return (f64)chain.size() * (1-rho) / (1+rho);
}

} // namespace analysis
} // namespace monteforge
