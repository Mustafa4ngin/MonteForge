#include "monteforge/rng.hpp"
#include "monteforge/error.hpp"
#include <cstring>
#include <random>

namespace monteforge {
namespace rng {

// SplitMix used for seeding other generators
static inline u64 splitmix64(u64& x) {
    u64 z = (x += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

Rng* make_rng(const std::string& name, u64 seed) {
    if (name == "pcg" || name == "pcg64") return new Pcg64(seed);
    if (name == "xoshiro" || name == "xoshiro256") return new Xoshiro256(seed);
    if (name == "splitmix" || name == "splitmix64") return new SplitMix64(seed);
    if (name == "philox" || name == "philox4x64") return new Philox4x64(seed, 0);
    // default robust choice
    return new Xoshiro256(seed);
}

std::vector<Rng*> make_parallel_streams(const std::string& base, u64 master_seed, int n) {
    std::vector<Rng*> out;
    out.reserve(n);
    u64 s = master_seed;
    Rng* master = make_rng(base, s);
    for (int i = 0; i < n; ++i) {
        Rng* r = master->clone();
        // each stream gets a big jump so they are independent
        r->jump( (u64(i) + 1) * 0x100000000ULL ); // large stride
        out.push_back(r);
    }
    delete master;
    return out;
}

} // namespace rng
} // namespace monteforge
