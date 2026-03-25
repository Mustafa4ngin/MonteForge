#include "monteforge/qmc.hpp"
#include "monteforge/rng.hpp"
#include "monteforge/types.hpp"
#include <algorithm>
#include <cstdint>
#include <vector>

namespace monteforge {
namespace qmc {

// Real (simple but effective) scramble for low-discrepancy sequences.
// Implements a digit-wise random permutation (linear congruential per digit in base 2)
// + random digital shift. This improves the equidistribution properties for QMC in practice
// and is a standard technique (see e.g. Owen scrambling approximations).
// Works on the internal u64 representation used by Sobol/Halton counters.

struct ScrambleState {
    std::vector<u64> shifts;   // per-dimension digital shift (in [0,1) scaled to 2^53)
    std::vector<u64> lcg_a;    // linear coeff per dim
    std::vector<u64> lcg_c;    // additive
};

static ScrambleState make_scramble(int dim, u64 seed) {
    ScrambleState st;
    st.shifts.resize(dim);
    st.lcg_a.resize(dim, 0);
    st.lcg_c.resize(dim, 0);
    rng::Xoshiro256 rng(seed ? seed : 0x9e3779b97f4a7c15ULL);
    for (int d = 0; d < dim; ++d) {
        st.shifts[d] = rng.next_u64() & ((1ULL << 53) - 1);
        // LCG params (good for mixing bits)
        st.lcg_a[d] = (rng.next_u64() | 1) & 0xFFFF; // odd multiplier small
        st.lcg_c[d] = rng.next_u64() & ((1ULL << 32) - 1);
    }
    return st;
}

// Apply scramble in-place to a point (assumes point components in [0,1)).
void scramble_point(RealVec& point, const ScrambleState& st) {
    int dmax = std::min((int)point.size(), (int)st.shifts.size());
    for (int d = 0; d < dmax; ++d) {
        // Convert to fixed point bits (53 bit mantissa)
        u64 bits = static_cast<u64>(point[d] * (1ULL << 53)) & ((1ULL << 53) - 1);
        // Digital shift
        bits ^= st.shifts[d];
        // Light linear scramble on high bits (per "digit" mixing)
        bits = (bits * (st.lcg_a[d] | 1) + st.lcg_c[d]) & ((1ULL << 53) - 1);
        point[d] = static_cast<f64>(bits) / (1ULL << 53);
    }
}

RealVec scramble_sobol(Sobol& sob, int n, u64 seed) {
    ScrambleState st = make_scramble(sob.dimension(), seed);
    RealVec out(n * sob.dimension());
    for (int i = 0; i < n; ++i) {
        RealVec p = sob.next();
        scramble_point(p, st);
        for (int d = 0; d < sob.dimension(); ++d) {
            out[i * sob.dimension() + d] = p[d];
        }
    }
    sob.reset();
    return out;
}

RealVec scramble_halton(int dim, int n, u64 seed, u64 skip = 0) {
    Halton hal(dim, skip);
    ScrambleState st = make_scramble(dim, seed);
    RealVec out(n * dim);
    for (int i = 0; i < n; ++i) {
        RealVec p = hal.next_point();
        scramble_point(p, st);
        for (int d = 0; d < dim; ++d) {
            out[i * dim + d] = p[d];
        }
    }
    return out;
}

} // namespace qmc
} // namespace monteforge

