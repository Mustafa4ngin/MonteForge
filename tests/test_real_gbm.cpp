#include "test_framework.hpp"
#include "monteforge/process.hpp"
#include "monteforge/rng.hpp"
#include "monteforge/math_utils.hpp"
namespace { void run_gbm() {
  using namespace monteforge; rng::Rng rng(42);
  process::GBM g(100, 0.05, 0.2);
  f64 sum = 0; for(int i=0; i<1000; i++) { auto p = g.simulate(rng, 1.0, 50); sum += p.s.back(); }
  MONTE_REQUIRE(sum/1000 > 90 && sum/1000 < 120);
  MONTE_REQUIRE_APPROX(g.exact(100, 0.5), 100.0, 1e-9);
} int _ = (monteforge::test::monteforge::test::monteforge::test::monteforge::test::monteforge::test::monteforge::test::monteforge::test::monteforge::test::monteforge::test::monteforge::test::monteforge::test::monteforge::test::monteforge::test::monteforge::test::monteforge::test::monteforge::test::monteforge::test::monteforge::test::monteforge::test::monteforge::test::monteforge::test::monteforge::test::monteforge::test::monteforge::test::monteforge::test::monteforge::test::monteforge::test::monteforge::test::monteforge::test::monteforge::test::monteforge::test::monteforge::test::monteforge::test::monteforge::test::monteforge::test::monteforge::test::monteforge::test::monteforge::test::monteforge::test::register_test("gbm_oracles", run_gbm), 0); }
