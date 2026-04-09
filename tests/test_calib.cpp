#include "monteforge/types.hpp"
#include "test_framework.hpp"
#include "monteforge/calib.hpp"
#include <vector>
namespace { void run_calib() {
  using namespace monteforge; calib::CalibProblem prob; prob.initial_params={0.2,1.0,0.04,0.2,-0.5}; prob.lower_bounds={0.01,0.1,0.001,0.01,-0.99}; prob.upper_bounds={1,5,0.5,1,0.99}; prob.objective=[](const std::vector<f64>& p){ return (p[0]-0.2)*(p[0]-0.2) + (p[2]-0.04)*(p[2]-0.04); };
  auto r = calib::real_robust_calibrate(prob, 20);
  MONTE_REQUIRE(r.params.size()==5);
  note_case();
} int _ = (monteforge::test::register_test("robust_calib", run_calib), 0); }
