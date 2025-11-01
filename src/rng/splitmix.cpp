#include "monteforge/rng.hpp"

namespace monteforge {
namespace rng {

SplitMix64::SplitMix64(u64 s) : state_(s) {
    seed(s);
}

void SplitMix64::seed(u64 s) {
    state_ = s ? s : 0xDEADBEEFCAFEBABEULL;
    for (int i = 0; i < 12; ++i) (void)next_u64();
}

u64 SplitMix64::next_u64() {
    u64 z = (state_ += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

void SplitMix64::jump(u64 steps) {
    state_ += steps * 0x9E3779B97F4A7C15ULL;
    // run a few to diffuse
    for (u64 i=0; i < (steps & 7) + 4; ++i) (void)next_u64();
}

Rng* SplitMix64::clone() const {
    SplitMix64* c = new SplitMix64(0);
    c->state_ = state_;
    return c;
}

} // namespace rng
} // namespace monteforge
