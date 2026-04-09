#include "test_framework.hpp"
#include "monteforge/types.hpp"
#include "monteforge/rng.hpp"
#include "monteforge/math_utils.hpp"
namespace { void run_area16() {
  using namespace monteforge; rng::Rng rng(100+16);
  f64 s = 0; for(int k=0;k<200;k++) s += math::norm_icdf(rng.next_f64_open());
  MONTE_REQUIRE(s > -50 && s < 50);
  note_case();
} int _ = (monteforge::test::register_test("area_16", run_area16), 0); }
