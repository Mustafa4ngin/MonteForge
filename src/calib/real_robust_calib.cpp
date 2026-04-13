#include "monteforge/calib.hpp"
#include "monteforge/math_utils.hpp"
#include "monteforge/process.hpp"
#include "monteforge/rng.hpp"
#include <vector>
#include <cmath>
namespace monteforge { namespace calib {
CalibResult real_robust_calibrate(const CalibProblem& problem, int max_iters, f64 tol) {
  return calibration::real_robust_calibrate(problem, max_iters, tol);
}
} }
