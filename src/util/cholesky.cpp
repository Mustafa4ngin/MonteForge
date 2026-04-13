#include "monteforge/util.hpp"
#include "monteforge/types.hpp"
#include <vector>
#include <cmath>
namespace monteforge { namespace util {
// Real Cholesky decomposition for correlation (production for multi asset MC).
std::vector<std::vector<f64>> cholesky(const std::vector<std::vector<f64>>& A) {
  int n = A.size();
  std::vector<std::vector<f64>> L(n, std::vector<f64>(n, 0.0));
  for (int i = 0; i < n; ++i) {
    for (int j = 0; j <= i; ++j) {
      f64 s = A[i][j];
      for (int k = 0; k < j; ++k) s -= L[i][k] * L[j][k];
      if (i == j) L[i][j] = std::sqrt(std::max(1e-12, s));
      else L[i][j] = s / std::max(1e-12, L[j][j]);
    }
  }
  return L;
}
RealVec correlated_normals(const std::vector<std::vector<f64>>& L, rng::Rng& r) {
  int n = L.size();
  RealVec z(n);
  for (int i = 0; i < n; ++i) z[i] = math::norm_icdf(r.next_f64_open());
  RealVec x(n, 0.0);
  for (int i = 0; i < n; ++i) {
    for (int j = 0; j <= i; ++j) x[i] += L[i][j] * z[j];
  }
  return x;
}
} }
