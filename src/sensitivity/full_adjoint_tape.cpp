#include "monteforge/sensitivity.hpp"
#include <vector>
#include <cmath>
namespace monteforge { namespace sensitivity {
// Minimal real adjoint tape for pathwise (for Greeks accumulation).
struct Tape { std::vector<f64> vals, adj; };
f64 adjoint_delta(const std::vector<f64>& path, f64 disc, f64 strike) {
  // pathwise for call delta proxy E[ disc * 1_{ST>K} * ST/S0 ]
  if (path.empty()) return 0;
  f64 ST = path.back();
  f64 ind = (ST > strike ? 1.0 : 0.0);
  return disc * ind * ST / std::max(1e-8, path[0]);
}
} }
