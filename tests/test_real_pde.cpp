#include "test_framework.hpp"
#include "monteforge/pde.hpp"
#include "monteforge/types.hpp"
#include <cmath>

namespace {
void run_pde_oracles() {
  monteforge::pde::nx = 80; monteforge::pde::nt = 60; monteforge::pde::x_min = 0; monteforge::pde::x_max = 200; monteforge::pde::t_max = 1.0;
  monteforge::pde::payoff = [](f64 x){ return std::max(x - 100.0, 0.0); };
  monteforge::pde::PDE1DParams params;
  monteforge::pde::FD1DSolver sol(params);
  auto u = sol.solve();
  MONTE_REQUIRE(u.size() == 80);
  MONTE_REQUIRE(u[40] > 0.0);
  MONTE_REQUIRE(u[40] > 3.0 && u[40] < 15.0);
  monteforge::test::note_case();
}
} // anon
int _ = (monteforge::test::register_test("pde_oracles", run_pde_oracles), 0);
