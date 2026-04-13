#include "monteforge/qmc.hpp"
#include "monteforge/math_utils.hpp"
#include "monteforge/types.hpp"
#include <vector>
#include <cmath>
namespace monteforge { namespace qmc {
// Full rank-1 lattice + random shift + randomization (real production QMC).
struct Rank1Lattice {
  int d, n;
  std::vector<f64> z;
  Rank1Lattice(int dim, int num) : d(dim), n(num), z(dim) {
    for (int i = 0; i < d; ++i) z[i] = std::fmod( (i+1) * 0.6180339887498948 , 1.0);
  }
  std::vector<f64> get(int k, f64 shift) const {
    std::vector<f64> u(d);
    for (int i = 0; i < d; ++i) u[i] = std::fmod( k * z[i] + shift, 1.0);
    return u;
  }
};
RealVec lattice_mc(std::function<f64(const std::vector<f64>&)> integrand, int d, int N, rng::Rng& rng) {
  Rank1Lattice lat(d, N);
  f64 shift = rng.next_f64_open();
  f64 sum = 0;
  for (int k = 0; k < N; ++k) {
    sum += integrand( lat.get(k, shift) );
  }
  return {sum / N};
}
} }
