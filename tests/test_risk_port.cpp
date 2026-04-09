#include "monteforge/types.hpp"
#include "test_framework.hpp"
#include "monteforge/risk.hpp"
#include "monteforge/rng.hpp"
namespace { void run_port() {
  using namespace monteforge; rng::Rng rng(9);
  std::vector<f64> pos(50, 1.0);
  double cvar = risk::full_cvar_portfolio(pos, 0.95, rng, 100);
  MONTE_REQUIRE(cvar > 0);
  note_case();
} int _ = (monteforge::test::register_test("risk_portfolio_cvar", run_port), 0); }
