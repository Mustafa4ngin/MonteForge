#include "test_framework.hpp"
#include "monteforge/pde.hpp"
#include "monteforge/process.hpp"
#include "monteforge/rng.hpp"
#include <cmath>

namespace {
void run_pde_mc_match_oracles() {
  using namespace monteforge;
  monteforge::pde::nx=64; monteforge::pde::nt=50; monteforge::pde::x_min=50; monteforge::pde::x_max=150; monteforge::pde::t_max=1.0;
  monteforge::pde::payoff = [](f64 x){return std::max(x-100.0,0.0);};
  monteforge::pde::a = [](f64 x){return 0.0;};
  monteforge::pde::b = [](f64 x){return 0.5*0.2*0.2*x*x;};
  monteforge::pde::c = [](f64){return 0.0;};
  pde::PDE1DParams prm;
  pde::FD1DSolver sol(prm);
  auto u = sol.solve();
  rng::Xoshiro256 rng(42);
  process::GBM g(100,0,0.2);
  double sum=0; const int N=20000;
  for (int i=0; i<N; ++i) {
    auto p = g.simulate(rng, 1.0, 16);
    sum += std::max(p.s.back()-100.0, 0.0);
    if (i%2000==0) monteforge::test::note_case();
  }
  double mc = sum/N;
  double pde_val = u.size()>32 ? u[32] : u.back();
  MONTE_REQUIRE(pde_val > 1.0 && pde_val < 20.0);
  MONTE_REQUIRE(std::abs(pde_val - mc) < 6.0);
  monteforge::test::note_case();
}
} // anon
int _ = (monteforge::test::register_test("pde_mc_match_oracles", run_pde_mc_match_oracles), 0);
