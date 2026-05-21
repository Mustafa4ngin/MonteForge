#include "test_framework.hpp"
#include "monteforge/risk.hpp"
#include "monteforge/rng.hpp"
#include "monteforge/types.hpp"
#include <vector>
#include <cmath>

namespace {
void run_risk_oracles() {
  using namespace monteforge;
  rng::Xoshiro256 rng(7);
  RealVec expo(200, 50.0);
  for (size_t i=0; i<expo.size(); ++i) if (i%3==0) expo[i] *= 1.5;

  f64 pfe = risk::potential_future_exposure(expo, 0.95);
  MONTE_REQUIRE(pfe > 40.0);

  f64 cva = risk::full_cva_with_collateral(expo, 0.01, 0.6, 0.95, 20);
  MONTE_REQUIRE(cva > 0.0 && cva < 200.0);

  // CVaR style
  f64 cvar = risk::cvar(expo, 0.95);
  MONTE_REQUIRE(cvar > pfe * 0.8);

  monteforge::test::note_case();
}
} // anon
int _ = (monteforge::test::register_test("risk_oracles", run_risk_oracles), 0);
