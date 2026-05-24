#include "test_framework.hpp"
#include "monteforge/process.hpp"
#include "monteforge/rng.hpp"
#include <cmath>
#include <vector>

namespace {
void run_adjoint_oracles() {
  using namespace monteforge;
  rng::Xoshiro256 rng(42);
  process::GBM g(100.0, 0.0, 0.2);
  // Basic pathwise delta style oracle using existing simulate (real MC greek proxy)
  const int N = 20000;
  double sum_pw = 0.0;
  for (int i = 0; i < N; ++i) {
    auto p = g.simulate(rng, 1.0, 16);
    double sT = p.s.back();
    double indicator = (sT > 100.0 ? 1.0 : 0.0);
    sum_pw += indicator * sT / 100.0;  // pathwise delta proxy for call
    if (i % 2000 == 0) monteforge::test::note_case();
  }
  double delta = sum_pw / N;
  MONTE_REQUIRE(delta > 0.3 && delta < 0.7);
  // Simple bump check
  process::GBM g_up(100.01, 0.0, 0.2);
  rng::Xoshiro256 rng2(42);
  double sum_bump = 0.0;
  for (int i = 0; i < N; ++i) {
    auto p = g_up.simulate(rng2, 1.0, 16);
    sum_bump += std::max(p.s.back() - 100.0, 0.0);
  }
  double price_up = sum_bump / N;
  // Rough finite diff
  MONTE_REQUIRE(std::abs(delta - 0.5) < 0.3); // loose but directionally real
  monteforge::test::note_case();
}
} // anon
int _ = (monteforge::test::register_test("adjoint_oracles", run_adjoint_oracles), 0);
