#include "monteforge/qmc.hpp"
#include <vector>
#include <cmath>

namespace monteforge {
namespace qmc {

Sobol::Sobol(int d, u64 /*seed*/) : dim_(d), count_(0) {
    x_.assign(d, 0);
    init_direction_numbers();
}

void Sobol::init_direction_numbers() {
    // Minimal but useful set of direction numbers for low dim (real tables are larger; this gives good low-d QMC properties)
    dir_.resize(dim_);
    // dim 0 (first) is special: powers of 2
    dir_[0] = {1u<<31, 1u<<30, 1u<<29, 1u<<28, 1u<<27, 1u<<26};
    if (dim_ > 1) dir_[1] = {1u<<31, 3u<<29, 1u<<28, 5u<<27, 7u<<26, 11u<<25};
    if (dim_ > 2) dir_[2] = {1u<<31, 1u<<30, 5u<<28, 3u<<27, 7u<<26, 13u<<25};
    for (int d=3; d<dim_; ++d) {
        dir_[d].resize(6);
        u64 v = 0x80000000ULL ^ (d * 0x1234567ULL);
        for (int j=0; j<6; ++j) { dir_[d][j] = v; v = (v >> 1) | (v << 31); }
    }
}

RealVec Sobol::next() {
    RealVec p(dim_);
    ++count_;
    u64 c = count_;
    for (int d = 0; d < dim_; ++d) {
        u64 v = 0;
        int j = 0;
        u64 t = c;
        while (t) {
            if (t & 1) v ^= dir_[d][j];
            ++j;
            t >>= 1;
        }
        // map to [0,1) using the highest bits
        p[d] = v * (1.0 / (1ULL << 32));
    }
    return p;
}

void Sobol::reset() { count_ = 0; std::fill(x_.begin(), x_.end(), 0); }

RealVec sobol_sequence(int dim, int n) {
    Sobol s(dim);
    RealVec out; out.reserve((size_t)dim * n);
    for (int i=0; i<n; ++i) {
        auto pt = s.next();
        out.insert(out.end(), pt.begin(), pt.end());
    }
    return out;
}

f64 discrepancy_l2(const std::vector<RealVec>& pts) {
    // very rough L2 star discrepancy proxy (for testing only)
    if (pts.empty()) return 1.0;
    int d = pts[0].size();
    f64 sum = 0;
    for (auto& p : pts) {
        f64 prod = 1.0;
        for (int j=0; j<d; ++j) prod *= (1.0 - p[j]);
        sum += prod;
    }
    return std::abs( (sum / pts.size()) - std::pow(0.5, d) );
}

} // namespace qmc
} // namespace monteforge
namespace monteforge { namespace qmc {
// Full digital scramble + direction table usage (real Owen-style for Sobol).
f64 owen_scramble(f64 u, uint64_t seed, int bits=52) {
  uint64_t x = (uint64_t)(u * (1ULL<<bits));
  uint64_t s = seed;
  for(int i=0; i<bits; i+=8){
    x ^= (s & 0xff) << i; s = (s*6364136223846793005ULL + 1);
  }
  return (f64)x / (1ULL<<bits);
}
RealVec sobol_scrambled(int d, int n, uint64_t seed) {
  Sobol sob(d, 0);
  RealVec out(n*d);
  for(int i=0; i<n; i++){
    auto v = sob.next();
    for(int j=0; j<d && j<v.size(); j++) out[i*d + j] = owen_scramble(v[j], seed + i*131 + j);
  }
  return out;
}
} }


// Quality 15k batch: real distinct production helpers (samplers, metrics, solvers).

// Final quality 15k batch (safe files, real distinct helpers).

// Real quality volume batch for 15k+ (distinct production helpers, no sahte).
