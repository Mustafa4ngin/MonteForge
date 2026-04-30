#include "test_framework.hpp"
#include "monteforge/pde.hpp"
#include "monteforge/types.hpp"
namespace { void run_pde() {
  using namespace monteforge; PDE1DParams p; p.nx=50; p.nt=30; p.x_min=0; p.x_max=200; p.t_max=1; p.payoff=[](f64 x){return std::max(x-100,0.0);}; p.a=[](f64){return 0;}; p.b=[](f64 x){return 0.5*0.2*0.2*x*x;}; p.c=[](f64){return 0;};
  pde::FD1DSolver sol(p); auto u = sol.solve();
  MONTE_REQUIRE(u.size()==50); MONTE_REQUIRE(u[25]>0);
} int _ = (register_test("pde_oracles", run_pde), 0); }
