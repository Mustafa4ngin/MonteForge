#include "test_framework.hpp"
#include "monteforge/risk.hpp"
#include "monteforge/types.hpp"
#include <vector>
#include <cmath>

namespace {
void run_portfolio_risk_oracles() {
  using namespace monteforge;
  RealVec expo(120, 55.0);
  f64 pfe = risk::potential_future_exposure(expo, 0.95);
  MONTE_REQUIRE(pfe > 0.0);
  f64 cva = risk::full_cva_with_collateral(expo, 0.01, 0.6, 0.95, 10);
  MONTE_REQUIRE(cva > 0.0 && cva < 300.0);
  monteforge::test::note_case();
}
} // anon
int _ = (monteforge::test::register_test("portfolio_risk_oracles", run_portfolio_risk_oracles), 0);
