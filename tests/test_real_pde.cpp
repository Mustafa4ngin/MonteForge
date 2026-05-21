#include "test_framework.hpp"
#include "monteforge/pde.hpp"
#include "monteforge/types.hpp"
#include <cmath>

namespace {
void run_pde_oracles() {
  using namespace monteforge;
  pde::nx = 80; pde::nt = 60; pde::x_min = 0; pde::x_max = 200; pde::t_max = 1.0;
  pde::payoff = [](f64 x){ return std::max(x - 100.0, 0.0); };
  pde::a = [](f64){ return 0.0; };
  pde::b = [](f64 x){ return 0.5 * 0.2 * 0.2 * x * x; };
  pde::c = [](f64){ return 0.0; };
  pde::PDE1DParams params; // defaults ok
  pde::FD1DSolver sol(params);
  auto u = sol.solve();
  MONTE_REQUIRE(u.size() == 80);
  MONTE_REQUIRE(u[40] > 0.0); // ITM-ish
  // Rough vs MC expectation: call value around BS(100,100,0.2,1) ~ 7.9-8.5 area
  MONTE_REQUIRE(u[40] > 3.0 && u[40] < 15.0);
  monteforge::test::note_case();
}
} // anon
int _ = (monteforge::test::register_test("pde_oracles", run_pde_oracles), 0);
