#include "monteforge/rng.hpp"
#include <cstdint>

namespace monteforge {
namespace rng {

Pcg64::Pcg64(u64 s) : state_(0), inc_(0x9E3779B97F4A7C15ULL | 1ULL) {
    seed(s);
}

void Pcg64::seed(u64 s) {
    state_ = 0U;
    inc_ = (s << 1u) | 1u; // must be odd
    // warm up
    (void)next_u64();
    state_ += s;
    (void)next_u64();
}

u64 Pcg64::next_u64() {
    u64 oldstate = state_;
    state_ = oldstate * 6364136223846793005ULL + inc_;
    u64 xorshifted = ((oldstate >> 18u) ^ oldstate) >> 27u;
    u64 rot = oldstate >> 59u;
    return (xorshifted >> rot) | (xorshifted << ((-rot) & 31u));
}

void Pcg64::jump(u64 steps) {
    // PCG jump: advance state by steps * multiplier using matrix exponent or simple loop for simplicity + correctness
    // For production we do a fast doubling style advance.
    u64 cur_mult = 6364136223846793005ULL;
    u64 cur_plus = inc_;
    u64 acc_mult = 1;
    u64 acc_plus = 0;
    while (steps) {
        if (steps & 1) {
            acc_mult = acc_mult * cur_mult;
            acc_plus = acc_plus * cur_mult + cur_plus;
        }
        cur_plus = cur_plus * (cur_mult + 1);
        cur_mult *= cur_mult;
        steps >>= 1;
    }
    state_ = state_ * acc_mult + acc_plus;
}

Rng* Pcg64::clone() const {
    Pcg64* c = new Pcg64(0);
    c->state_ = state_;
    c->inc_ = inc_;
    return c;
}

} // namespace rng
} // namespace monteforge
