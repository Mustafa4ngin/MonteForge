#include "monteforge/types.hpp"
#include "test_framework.hpp"
using monteforge::f64;
#include "monteforge/analysis.hpp"
#include "monteforge/rng.hpp"
#include <functional>
namespace { void run_mlmc() {
  using namespace monteforge; rng::Rng rng(3);
  auto lev = [](rng::Rng& r, int l){ f64 v=1.0/(1<<l); for(int i=0;i<20;i++) v += r.next_f64_open()*0.001; return v; };
  auto res = analysis::mlmc_expectation(lev, 3, 200, rng);
  MONTE_REQUIRE(res.estimate > 0.5 && res.estimate < 2.0);
  note_case();
} int _ = (monteforge::test::register_test("mlmc_pilot", run_mlmc), 0); }
