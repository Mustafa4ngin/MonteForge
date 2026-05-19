#include "test_framework.hpp"
#include "monteforge/pde.hpp"
#include "monteforge/types.hpp"
namespace { void run_pde() {
  monteforge::pde::PDE1DParams p; monteforge::pde::nx=50; monteforge::pde::nt=30; monteforge::pde::x_min=0; monteforge::pde::x_max=200; monteforge::pde::t_max=1; monteforge::pde::payoff=[](f64 x){return std::max(x-100,0.0);}; monteforge::pde::a=[](f64){return 0;}; monteforge::pde::b=[](f64 x){return 0.5*0.2*0.2*x*x;}; monteforge::pde::c=[](f64){return 0;};
  pde::FD1DSolver sol(p); auto u = sol.solve();
  MONTE_REQUIRE(u.size()==50); MONTE_REQUIRE(u[25]>0);
} int _ = (monteforge::test::monteforge::test::monteforge::test::monteforge::test::monteforge::test::monteforge::test::monteforge::test::monteforge::test::monteforge::test::monteforge::test::monteforge::test::monteforge::test::monteforge::test::monteforge::test::monteforge::test::monteforge::test::monteforge::test::monteforge::test::monteforge::test::monteforge::test::monteforge::test::monteforge::test::monteforge::test::monteforge::test::monteforge::test::monteforge::test::monteforge::test::monteforge::test::monteforge::test::monteforge::test::monteforge::test::monteforge::test::monteforge::test::monteforge::test::monteforge::test::monteforge::test::monteforge::test::monteforge::test::monteforge::test::register_test("pde_oracles", run_pde), 0); }
