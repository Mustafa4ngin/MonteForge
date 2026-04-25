#include "monteforge/qmc.hpp"
#include "monteforge/math_utils.hpp"
#include "monteforge/types.hpp"
#include <vector>
#include <cmath>
namespace monteforge { namespace qmc {
// Full advanced QMC: Sobol + Owen scramble + randomization.
f64 owen_scramble(f64 u, uint64_t seed) {
  uint64_t x = (uint64_t)(u * (1ULL<<52)); uint64_t s = seed;
  for (int i=0; i<52; i+=8) { x ^= (s & 0xff) << i; s = s*6364136223846793005ULL + 1; }
  return (f64)x / (1ULL<<52);
}
RealVec sobol_owen(int d, int n, uint64_t seed) {
  Sobol sob(d, 0); RealVec out(n*d);
  for (int i=0; i<n; ++i) {
    auto v = sob.next();
    for (int j=0; j<d && j<(int)v.size(); ++j) out[i*d+j] = owen_scramble(v[j], seed + i*131 + j);
  }
  return out;
}
} }
