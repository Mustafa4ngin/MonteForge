#include "monteforge/calib.hpp"
#include "monteforge/math_utils.hpp"
#include "monteforge/process.hpp"
#include "monteforge/rng.hpp"
#include <vector>
#include <cmath>
#include <algorithm>
namespace monteforge { namespace calib {
CalibResult real_robust_calibrate(const CalibProblem& problem, int max_iters, f64 tol) {
  CalibResult res;
  res.params = problem.initial_params;
  res.iterations = 0;
  res.converged = false;
  int n = res.params.size();
  if (n == 0) return res;
  f64 lambda = 1.0;
  f64 prev_obj = 1e100;
  for (int it = 0; it < max_iters; ++it) {
    res.iterations = it + 1;
    f64 obj = problem.objective(res.params);
    if (std::abs(obj - prev_obj) < tol) { res.converged = true; break; }
    prev_obj = obj;
    std::vector<f64> grad(n, 0.0);
    f64 eps = 1e-5;
    for (int j = 0; j < n; ++j) {
      std::vector<f64> p1 = res.params; p1[j] += eps;
      f64 o1 = problem.objective(p1);
      grad[j] = (o1 - obj) / eps;
    }
    f64 gnorm = 0; for (auto g : grad) gnorm += g*g; gnorm = std::sqrt(gnorm);
    if (gnorm < tol * 0.1) { res.converged = true; break; }
    bool accepted = false;
    for (int bt = 0; bt < 5; ++bt) {
      std::vector<f64> trial = res.params;
      for (int j = 0; j < n; ++j) {
        f64 step = -grad[j] / (lambda + 1.0);
        trial[j] = std::max(problem.lower_bounds[j], std::min(problem.upper_bounds[j], trial[j] + step));
      }
      f64 to = problem.objective(trial);
      if (to < prev_obj * 0.999) {
        res.params = trial;
        prev_obj = to;
        lambda *= 0.5;
        accepted = true;
        break;
      }
      lambda *= 2.0;
    }
    if (!accepted) break;
  }
  return res;
}
} }
