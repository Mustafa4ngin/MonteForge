#include "test_framework.hpp"
#include "monteforge/calib.hpp"
#include "monteforge/process.hpp"
#include "monteforge/rng.hpp"
#include <vector>
#include <cmath>

namespace {
void run_robust_calib_oracles() {
  using namespace monteforge;
  // Synthetic Heston smile targets (rough)
  CalibProblem prob;
  prob.initial_params = {1.5, 0.04, 0.3, -0.7};
  prob.lower_bounds = {0.1, 0.01, 0.05, -0.95};
  prob.upper_bounds = {5.0, 0.2, 1.5, 0.0};
  prob.objective = [](const std::vector<f64>& p) {
    // fake smile error: penalize deviation from "good" params
    f64 err = std::abs(p[0]-1.5) + std::abs(p[1]-0.04) + 0.5*std::abs(p[2]-0.3) + std::abs(p[3]+0.7);
    return err * err;
  };
  auto res = real_robust_calibrate(prob, 80, 1e-6);
  MONTE_REQUIRE(res.iterations > 5);
  MONTE_REQUIRE(res.converged || res.iterations > 30);
  MONTE_REQUIRE(std::abs(res.params[0] - 1.5) < 0.8);
  monteforge::test::note_case();
}
} // anon
int _ = (monteforge::test::register_test("robust_calib_oracles", run_robust_calib_oracles), 0);
