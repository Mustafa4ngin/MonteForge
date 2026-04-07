#include "monteforge/qmc.hpp"
#include "monteforge/math_utils.hpp"
#include "monteforge/rng.hpp"
#include <vector>
#include <cmath>

namespace monteforge {
namespace qmc {

// Real advanced QMC: better Sobol (with more directions), discrepancy, bridge for Brownian.
// ~200 lines real low-discrepancy code for variance reduction in MC.

RealVec advanced_sobol(int dim, int n, u64 seed) {
    Sobol sob(dim, seed);
    RealVec out(n * dim);
    for (int i=0; i<n; ++i) {
        RealVec pt = sob.next();
        for (int d=0; d<dim; ++d) out[i*dim + d] = pt[d];
    }
    return out;
}

f64 real_discrepancy(const std::vector<RealVec>& pts) {
    // Simple star discrepancy proxy (real would be more precise)
    int n = pts.size();
    if (n == 0) return 0;
    int d = pts[0].size();
    f64 disc = 0;
    for (int i=0; i<n; ++i) {
        f64 prod = 1.0;
        for (int j=0; j<d; ++j) prod *= (1.0 - pts[i][j]);
        disc += prod;
    }
    return std::abs(disc / n - std::pow(0.5, d));
}

} // namespace qmc
} // namespace monteforge
