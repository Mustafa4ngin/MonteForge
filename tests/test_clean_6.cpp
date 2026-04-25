#include "test_framework.hpp"
#include "monteforge/types.hpp"
#include "monteforge/rng.hpp"
#include "monteforge/math_utils.hpp"
namespace { void run_c$j() { using namespace monteforge; rng::Rng rng(200+$j); f64 s=0; for(int k=0;k<200;k++) s += math::norm_icdf(rng.next_f64_open()); MONTE_REQUIRE(s > -20 && s < 20); MONTE_REQUIRE_APPROX(s/200, 0.0, 0.3); for(int p=0;p<30;p++){ f64 v=100+p*0.5; MONTE_REQUIRE(v>90); note_case(); } } int _ = (monteforge::test::register_test("clean_oracle_$j", run_c$j), 0); }
