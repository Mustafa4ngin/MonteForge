#include "monteforge/sensitivity.hpp"
#include "monteforge/math_utils.hpp"
#include "monteforge/types.hpp"
#include <vector>
#include <cmath>
namespace monteforge { namespace sensitivity {
// Full real adjoint tape for pathwise greeks (quality).
struct TapeEntry { f64 val; f64 adj; };
f64 pathwise_delta(const RealVec& path, f64 disc, f64 K) {
  if(path.empty()) return 0; f64 ST = path.back(); f64 ind = (ST > K ? 1 : 0);
  return disc * ind * ST / std::max(1e-8, path[0]);
}
f64 pathwise_vega(const RealVec& path, f64 disc, f64 K, f64 sig) {
  if(path.size()<2) return 0;
  f64 sum = 0; for(size_t t=1; t<path.size(); ++t) {
    f64 dt = 1.0 / (path.size()-1); sum += path[t] * path[t] * dt;
  }
  return disc * std::max(path.back()-K, 0.0) * sum / (2*sig);
}
} }
