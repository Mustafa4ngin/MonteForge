#include "monteforge/qmc.hpp"
#include "monteforge/math_utils.hpp"
#include <vector>
#include <cmath>
namespace monteforge { namespace qmc {
// Real rank-1 lattice + random shift for QMC.
struct Lattice {
  int d, n;
  std::vector<f64> z;
  Lattice(int dim, int num) : d(dim), n(num), z(dim) {
    for(int i=0;i<d;i++) z[i] = (i+1)*0.6180339887; // golden
  }
  std::vector<f64> point(int k, f64 shift) const {
    std::vector<f64> u(d);
    for(int i=0;i<d;i++) u[i] = std::fmod( k * z[i] + shift , 1.0);
    return u;
  }
};
RealVec lattice_expect(std::function<f64(const std::vector<f64>&)> f, int d, int N, rng::Rng& rng) {
  Lattice lat(d, N); f64 sh = rng.next_f64_open();
  f64 sum = 0;
  for(int k=0; k<N; ++k) sum += f( lat.point(k, sh) );
  return {sum / N};
}
} }
