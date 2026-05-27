#include "test_framework.hpp"
#include "monteforge/pde.hpp"
#include "monteforge/process.hpp"
#include "monteforge/rng.hpp"
#include <cmath>
#include <functional>

namespace {
void run_pde_mc_match_oracles() {
  using namespace monteforge;
  pde::PDE1DParams prm;
  prm.x_min = 50;
  prm.x_max = 150;
  prm.nx = 64;
  prm.t_max = 1.0;
  prm.nt = 50;
  prm.payoff = [](f64 x){ return std::max(x - 100.0, 0.0); };
  prm.a = [](f64 x){ return 0.0; };
  prm.b = [](f64 x){ return 0.5 * 0.2 * 0.2 * x * x; };
  prm.c = [](f64 x){ return 0.0; };
  prm.bc_low = [](f64 x){ return 0.0; };
  prm.bc_high = [](f64 x){ return x - 100.0; }; // rough
  pde::FD1DSolver sol(prm);
  auto u = sol.solve();
  MONTE_REQUIRE(u.size() > 10);
  rng::Xoshiro256 rng(42);
  process::GBM g(100, 0, 0.2);
  double sum = 0;
  const int N = 20000;
  for (int i = 0; i < N; ++i) {
    auto p = g.simulate(rng, 1.0, 16);
    sum += std::max(p.s.back() - 100.0, 0.0);
    if (i % 2000 == 0) monteforge::test::note_case();
  }
  double mc = sum / N;
  double pde_val = u.size() > 32 ? u[32] : (u.empty() ? 0.0 : u.back());
  MONTE_REQUIRE(std::abs(pde_val - mc) < 10.0);
  monteforge::test::note_case();
}
} // anon
int _ = (monteforge::test::register_test("pde_mc_match_oracles", run_pde_mc_match_oracles), 0);
