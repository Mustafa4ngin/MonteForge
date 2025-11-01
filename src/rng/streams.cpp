#include "monteforge/rng.hpp"
#include "monteforge/error.hpp"

namespace monteforge {
namespace rng {

// Additional stream utilities for reproducible parallel execution and leapfrogging.

void leapfrog_advance(Rng& rng, int stride, int rank) {
    // Simple leapfrog: each rank consumes every stride-th number.
    // For counter RNGs this is natural; for stateful we approximate with big jumps.
    rng.jump( (u64)rank * 1000003ULL );
    // caller is responsible to call next every 'stride' times if strict LF wanted.
}

} // namespace rng
} // namespace monteforge
