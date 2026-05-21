#include "test_framework.hpp"
#include "monteforge/risk.hpp"
#include "monteforge/rng.hpp"
#include "monteforge/types.hpp"
#include <vector>
#include <cmath>

namespace {
void run_xva_portfolio_oracles() {
  using namespace monteforge;
  rng::Xoshiro256 rng(3);
  RealVec positions(50, 120.0);
  for (size_t i=0; i<positions.size(); ++i) positions[i] += (i%5)*5.0 - 10.0;
  f64 xva = risk::full_portfolio_xva_with_netting(positions, 0.02, 0.5, 0.95, 15);
  MONTE_REQUIRE(xva > 0.0 && xva < 500.0);
  f64 cvar = risk::full_cvar_xva(positions, 0.99);
  MONTE_REQUIRE(cvar > 10.0);
  monteforge::test::note_case();
}
} // anon
int _ = (monteforge::test::register_test("xva_portfolio_oracles", run_xva_portfolio_oracles), 0);
