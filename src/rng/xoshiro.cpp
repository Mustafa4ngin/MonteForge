#include "monteforge/rng.hpp"
#include <array>
#include <cstdint>

namespace monteforge {
namespace rng {

static inline u64 rotl(const u64 x, int k) {
    return (x << k) | (x >> (64 - k));
}

Xoshiro256::Xoshiro256(u64 s) {
    seed(s);
}

void Xoshiro256::seed(u64 s) {
    u64 x = s;
    for (int i=0; i<4; ++i) {
        x = x * 0x9E3779B97F4A7C15ULL + 1;
        s_[i] = x ^ (x >> 27);
    }
    // scramble a bit
    for (int i=0; i<16; ++i) (void)next_u64();
}

u64 Xoshiro256::next_u64() {
    const u64 result = rotl(s_[1] * 5, 7) * 9;
    const u64 t = s_[1] << 17;
    s_[2] ^= s_[0];
    s_[3] ^= s_[1];
    s_[1] ^= s_[2];
    s_[0] ^= s_[3];
    s_[2] ^= t;
    s_[3] = rotl(s_[3], 45);
    return result;
}

void Xoshiro256::jump(u64 steps) {
    // We implement a practical jump by calling next many times for small steps,
    // and for large steps we use the known jump polynomial for xoshiro256** (precomputed 2^128 jump is huge, here we do 2^64 style stride by mixing).
    // For MC substreams we accept a fast approximate independent advance by large loop + state mix.
    if (steps < 100000) {
        for (u64 i=0; i<steps; ++i) (void)next_u64();
        return;
    }
    // large jump: mix in counter and run a few rounds of the state transition
    u64 mix = steps ^ 0xD2B74407B1CE6E93ULL;
    for (int r=0; r<8; ++r) {
        s_[0] ^= mix; mix = rotl(mix, 23) + 0x9E3779B97F4A7C15ULL;
        (void)next_u64();
        (void)next_u64();
    }
}

Rng* Xoshiro256::clone() const {
    Xoshiro256* c = new Xoshiro256(0);
    c->s_ = s_;
    return c;
}

} // namespace rng
} // namespace monteforge
