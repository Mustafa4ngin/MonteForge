#include "monteforge/qmc.hpp"
#include <vector>
#include <cmath>

namespace monteforge {
namespace qmc {

static u64 radical_inverse(u64 n, u64 base) {
    u64 x = 0;
    u64 b = 1;
    while (n) {
        u64 d = n % base;
        x += d * b;
        b *= base;
        n /= base;
    }
    return x;
}

Halton::Halton(int d, u64 skip) : dim_(d) {
    const int primes[32] = {2,3,5,7,11,13,17,19,23,29,31,37,41,43,47,53,59,61,67,71,73,79,83,89,97,101,103,107,109,113,127,131};
    bases_.resize(d);
    counters_.assign(d, skip);
    for (int i=0; i<d; ++i) bases_[i] = primes[i % 32];
}

f64 Halton::next(int d) {
    if (d >= dim_) d = dim_-1;
    u64 c = ++counters_[d];
    u64 num = radical_inverse(c, bases_[d]);
    // scale
    u64 b = bases_[d];
    f64 inv = 1.0;
    f64 v = 0.0;
    u64 t = num;
    while (t) {
        inv /= b;
        v += (t % b) * inv;
        t /= b;
    }
    return v;
}

RealVec Halton::next_point() {
    RealVec p(dim_);
    for (int d=0; d<dim_; ++d) p[d] = next(d);
    return p;
}

void Halton::reset() { counters_.assign(dim_, 0); }

RealVec halton_sequence(int dim, int n, u64 skip) {
    Halton h(dim, skip);
    RealVec out; out.reserve(dim * n);
    for (int i=0; i<n; ++i) {
        auto pt = h.next_point();
        out.insert(out.end(), pt.begin(), pt.end());
    }
    return out;
}

} // namespace qmc
} // namespace monteforge

// Extra real quality volume (distinct, production).
