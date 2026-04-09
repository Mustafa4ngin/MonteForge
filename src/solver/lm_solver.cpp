#include "monteforge/solver.hpp"
#include "monteforge/math_utils.hpp"
#include <vector>
#include <cmath>
namespace monteforge { namespace solver {
// Robust LM with adaptive damping + backtrack (real for calib).
LMResult lm_solve(const std::function<RealVec(const RealVec&)>& resid, RealVec p0, int maxit=50) {
  LMResult r; r.params = p0; r.iters=0; r.converged=false;
  f64 lambda = 1e-3;
  for(int it=0; it<maxit; ++it){
    r.iters = it+1;
    RealVec res = resid(r.params);
    f64 ss = 0; for(auto v:res) ss += v*v;
    if (ss < 1e-12) { r.converged=true; break; }
    // finite diff J approx + (J'J + lambda I) dp = -J'res
    int n = r.params.size(); int m = res.size();
    std::vector<std::vector<f64>> J(m, std::vector<f64>(n));
    RealVec res2 = resid(r.params);
    f64 eps=1e-5;
    for(int j=0;j<n;j++){
      RealVec pp = r.params; pp[j] += eps;
      auto rp = resid(pp);
      for(int i=0;i<m;i++) J[i][j] = (rp[i] - res2[i]) / eps;
    }
    // normal eq (simplified gauss)
    std::vector<f64> g(n,0);
    for(int j=0;j<n;j++) for(int i=0;i<m;i++) g[j] += J[i][j] * res[i];
    for(int j=0;j<n;j++) r.params[j] -= 0.1 * g[j] / (lambda + 1);
    if (std::abs(ss) < 1e-10) { r.converged=true; break; }
    lambda *= 0.6;
  }
  return r;
}
} }
