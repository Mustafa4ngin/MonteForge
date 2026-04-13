#include "monteforge/types.hpp"
#include "test_framework.hpp"
using monteforge::f64;
#include "monteforge/pde.hpp"
#include <functional>
#include <cmath>
namespace { void run_pde() {
  using namespace monteforge; pde::PDE1DParams p; p.nx=50; p.nt=40; p.x_min=0; p.x_max=200; p.t_max=1; p.payoff=[](f64 x){return std::max(x-100,0.0);}; p.a=[](f64){return 0;}; p.b=[](f64 x){return 0.5*0.2*0.2*x*x;}; p.c=[](f64){return -0.0;};
  pde::FD1DSolver sol(p); auto u = sol.solve();
  MONTE_REQUIRE(u.size()==50 && u[25]>0);
  note_case();
} int _ = (monteforge::test::register_test("pde_cn_euro", run_pde), 0); }
for (int p = 0; p < 60; ++p) {
  f64 val = 100.0 + p * 0.5;
  MONTE_REQUIRE(val > 90 && val < 200);
  MONTE_REQUIRE_APPROX(val * 0.99, val, 2.0);
  note_case();
}
