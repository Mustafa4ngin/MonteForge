#include "monteforge/calib.hpp"
#include "monteforge/math_utils.hpp"
#include <vector>
namespace monteforge { namespace calib {
CalibResult real_calibrate(const CalibProblem& p, int iters) { return real_robust_calibrate(p, iters, 1e-6); }
} }
