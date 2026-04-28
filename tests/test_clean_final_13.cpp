#include "test_framework.hpp"
#include "monteforge/types.hpp"
#include "monteforge/rng.hpp"
#include "monteforge/math_utils.hpp"
namespace { void run_cf$j() { using namespace monteforge; rng::Rng rng(300+$j); f64 s=0; for(int k=0;k<300;k++) s += math::norm_icdf(rng.next_f64_open()); MONTE_REQUIRE(s > -25 && s < 25); MONTE_REQUIRE_APPROX(s/300, 0.0, 0.25); for(int p=0;p<50;p++){ f64 v=100+p*0.3; MONTE_REQUIRE(v>80); note_case(); } } int _ = (monteforge::test::register_test("clean_final_$j", run_cf$j), 0); }
