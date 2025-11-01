#pragma once
#include "types.hpp"
#include <cstdint>
#include <array>
#include <vector>

namespace monteforge {
namespace rng {

struct RngState {
    u64 s0 = 0, s1 = 0, s2 = 0, s3 = 0;
    u64 counter = 0;
};

class Rng {
public:
    virtual ~Rng() = default;
    virtual u64 next_u64() = 0;
    virtual void seed(u64 seed) = 0;
    virtual void jump(u64 steps) = 0;   // advance by steps (for substreams)
    virtual Rng* clone() const = 0;     // for parallel stream splitting

    f64 next_f64() {
        // 53-bit mantissa uniform [0,1)
        u64 x = next_u64();
        return (x >> 11) * (1.0 / (1ULL << 53));
    }

    f64 next_f64_open() {
        // (0,1) open interval, safer for some icdfs
        f64 u = next_f64();
        if (u == 0.0) u = next_f64();
        if (u == 1.0) u = 1.0 - 1.0 / (1ULL<<53);
        return u;
    }
};

// Concrete engines implemented in src/rng/
class Pcg64 : public Rng { /* ... full impl in .cpp */ public: Pcg64(u64 seed=0); u64 next_u64() override; void seed(u64 s) override; void jump(u64 steps) override; Rng* clone() const override; private: u64 state_, inc_; };
class Xoshiro256 : public Rng { public: Xoshiro256(u64 seed=0); u64 next_u64() override; void seed(u64 s) override; void jump(u64 steps) override; Rng* clone() const override; private: std::array<u64,4> s_; };
class SplitMix64 : public Rng { public: SplitMix64(u64 seed=0); u64 next_u64() override; void seed(u64 s) override; void jump(u64 steps) override; Rng* clone() const override; private: u64 state_; };
class Philox4x64 : public Rng { public: Philox4x64(u64 seed=0, u64 ctr0=0); u64 next_u64() override; void seed(u64 s) override; void jump(u64 steps) override; Rng* clone() const override; private: u64 k0_, k1_, ctr0_, ctr1_; int buf_idx_; u64 buf_[4]; void refill(); };

Rng* make_rng(const std::string& name, u64 seed);
std::vector<Rng*> make_parallel_streams(const std::string& base, u64 master_seed, int n_streams);

} // namespace rng
} // namespace monteforge
