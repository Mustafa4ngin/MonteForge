#include "test_framework.hpp"
#include "monteforge/risk.hpp"
#include "monteforge/rng.hpp"
namespace { void run_risk() {
  using namespace monteforge; rng::Rng rng(7);
  RealVec expo(100, 50.0);
  f64 pfe = risk::potential_future_exposure(expo, 0.95);
  MONTE_REQUIRE(pfe > 0);
  f64 cva = risk::full_cva_with_collateral(expo, 0.01, 0.6, 0.95, 10);
  MONTE_REQUIRE(cva > 0 && cva < 100);
} int _ = (monteforge::test::monteforge::test::monteforge::test::monteforge::test::monteforge::test::monteforge::test::monteforge::test::monteforge::test::monteforge::test::monteforge::test::monteforge::test::monteforge::test::monteforge::test::monteforge::test::monteforge::test::monteforge::test::monteforge::test::monteforge::test::monteforge::test::monteforge::test::monteforge::test::monteforge::test::monteforge::test::monteforge::test::monteforge::test::monteforge::test::monteforge::test::monteforge::test::monteforge::test::monteforge::test::monteforge::test::monteforge::test::monteforge::test::monteforge::test::monteforge::test::monteforge::test::monteforge::test::monteforge::test::monteforge::test::register_test("risk_oracles", run_risk), 0); }
