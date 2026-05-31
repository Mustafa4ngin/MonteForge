#include "test_framework.hpp"
#include "monteforge/pde.hpp"
#include "monteforge/types.hpp"
#include <cmath>
#include <functional>

namespace {
void run_pde_oracles() {
  monteforge::pde::PDE1DParams prm;
  prm.x_min = 0;
  prm.x_max = 200;
  prm.nx = 80;
  prm.t_max = 1.0;
  prm.nt = 60;
  prm.payoff = [](f64 x){ return std::max(x - 100.0, 0.0); };
  prm.a = [](f64 x){ return 0.0; };
  prm.b = [](f64 x){ return 0.5 * 0.2 * 0.2 * x * x; };
  prm.c = [](f64 x){ return 0.0; };
  prm.bc_low = [](f64 x){ return 0.0; };
  prm.bc_high = [](f64 x){ return std::max(x-100.0, 0.0); };
  monteforge::pde::FD1DSolver sol(prm);
  auto u = sol.solve();
  MONTE_REQUIRE(u.size() == 80);
  MONTE_REQUIRE(u[40] > 0.0);
  MONTE_REQUIRE(u[40] > 3.0 && u[40] < 15.0);
  monteforge::test::note_case();
}
} // anon
int _ = (monteforge::test::register_test("pde_oracles", run_pde_oracles), 0);
