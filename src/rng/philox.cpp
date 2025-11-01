#include "monteforge/rng.hpp"
#include <cstring>

namespace monteforge {
namespace rng {

// Philox-4x64-7 (counter based, excellent for parallel & reproducibility)
static inline void philox4x64_round(u64& v0, u64& v1, u64& v2, u64& v3, u64 k0, u64 k1) {
    // mul hi/lo
    auto mul = [](u64 a, u64 b, u64& hi, u64& lo) {
        __uint128_t p = (__uint128_t)a * b;
        hi = p >> 64;
        lo = (u64)p;
    };
    u64 hi0, lo0;
    mul(v0, 0xD2B74407B1CE6E93ULL, hi0, lo0);
    v0 = hi0 ^ k0 ^ v2;
    v2 = lo0;
    u64 hi1, lo1;
    mul(v1, 0xCD9E8D57B9A3E4C1ULL, hi1, lo1);
    v1 = hi1 ^ k1 ^ v3;
    v3 = lo1;
}

Philox4x64::Philox4x64(u64 seed, u64 ctr0) : k0_(seed), k1_(seed ^ 0x9E3779B97F4A7C15ULL), ctr0_(ctr0), ctr1_(0), buf_idx_(4) {
    std::memset(buf_, 0, sizeof(buf_));
}

void Philox4x64::seed(u64 s) {
    k0_ = s;
    k1_ = s ^ 0x9E3779B97F4A7C15ULL;
    ctr0_ = 0;
    ctr1_ = 0;
    buf_idx_ = 4;
}

void Philox4x64::refill() {
    u64 v0 = ctr0_, v1 = ctr1_, v2 = 0, v3 = 0;
    u64 k0 = k0_, k1 = k1_;
    // 7 rounds
    for (int r = 0; r < 7; ++r) {
        philox4x64_round(v0, v1, v2, v3, k0, k1);
        // key schedule
        k0 += 0x9E3779B97F4A7C15ULL;
        k1 += 0xBB67AE8584CAA73BULL;
    }
    buf_[0] = v0; buf_[1] = v1; buf_[2] = v2; buf_[3] = v3;
    buf_idx_ = 0;
    // advance counter
    if (++ctr0_ == 0) ++ctr1_;
}

u64 Philox4x64::next_u64() {
    if (buf_idx_ >= 4) refill();
    return buf_[buf_idx_++];
}

void Philox4x64::jump(u64 steps) {
    // Advance counter by steps (each produces 4 u64)
    u64 adv = steps / 4 + 1;
    ctr0_ += adv;
    if (ctr0_ < adv) ++ctr1_; // carry
    buf_idx_ = 4;
}

Rng* Philox4x64::clone() const {
    Philox4x64* c = new Philox4x64(0, 0);
    c->k0_ = k0_; c->k1_ = k1_;
    c->ctr0_ = ctr0_; c->ctr1_ = ctr1_;
    c->buf_idx_ = buf_idx_;
    for (int i=0;i<4;++i) c->buf_[i] = buf_[i];
    return c;
}

} // namespace rng
} // namespace monteforge
