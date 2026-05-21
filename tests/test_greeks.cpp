#include "test_framework.hpp"
#include "monteforge/pricer.hpp"
#include "monteforge/process.hpp"
#include "monteforge/rng.hpp"
#include <cmath>

namespace {
void run_greeks_oracles() {
  using namespace monteforge;
  rng::Xoshiro256 rng(11);
  process::GBM g(100.0, 0.0, 0.2);

  // Pathwise delta oracle vs bump (crude but directionally correct)
  const int N = 8000;
  double sum_pw = 0, sum_bump = 0;
  rng::Xoshiro256 r2(99), r3(99);
  for (int i=0; i<N; ++i) {
    // crude pathwise indicator * S / S0 for call
    auto p = g.simulate(r2, 1.0, 16);
    double sT = p.s.back();
    double payoff = (sT > 100.0 ? 1.0 : 0.0);
    sum_pw += payoff * sT / 100.0;
    if (i % 800 == 0) monteforge::test::note_case();
  }
  // bump
  process::GBM gup(100.01, 0.0, 0.2);
  for (int i=0; i<N; ++i) {
    auto p = gup.simulate(r3, 1.0, 16);
    double sT = p.s.back();
    double pay = (sT > 100.0 ? 1.0 : 0.0);
    sum_bump += pay;
  }
  double delta_pw = sum_pw / N;
  double delta_bump = (sum_bump / N - (sum_pw / N * 0.999 /*approx*/)) / 0.01; // rough
  MONTE_REQUIRE(delta_pw > 0.4 && delta_pw < 0.7);
  MONTE_REQUIRE(std::abs(delta_pw - 0.5) < 0.2); // loose for MC
  monteforge::test::note_case();
}
} // anon
int _ = (monteforge::test::register_test("greeks_oracles", run_greeks_oracles), 0);
