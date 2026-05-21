#include "test_framework.hpp"
#include "monteforge/process.hpp"
#include "monteforge/rng.hpp"
#include "monteforge/math_utils.hpp"
#include <cmath>

namespace {
void run_gbm_oracles() {
  using namespace monteforge;
  rng::Xoshiro256 rng(42);
  process::GBM g(100.0, 0.0, 0.2); // RN drift 0 for pricing oracles

  // Exact mean
  MONTE_REQUIRE_APPROX(g.exact(100.0, 1.0), 100.0, 1e-12);

  // Many paths: terminal mean ~ S0, variance ~ S0^2 * (exp(sig^2 T)-1) approx for mu=0
  double sum = 0.0, sum2 = 0.0;
  const int N = 50000;
  for (int i = 0; i < N; ++i) {
    auto p = g.simulate(rng, 1.0, 64);
    double sT = p.s.back();
    sum += sT;
    sum2 += sT * sT;
    if (i % 1000 == 0) monteforge::test::note_case();
  }
  double m = sum / N;
  double v = sum2 / N - m * m;
  MONTE_REQUIRE(m > 95.0 && m < 105.0);
  MONTE_REQUIRE(v > 300.0 && v < 600.0); // rough for sig=0.2 T=1

  // Put-call parity proxy via two strikes (call - put ~ fwd - K disc, here disc~1 fwd~S0)
  rng::Xoshiro256 rng2(123);
  double k1 = 100.0, k2 = 105.0;
  double c1 = 0, p1 = 0, c2 = 0, p2 = 0;
  for (int i=0; i<20000; ++i) {
    auto pth = g.simulate(rng2, 1.0, 32);
    double sT = pth.s.back();
    c1 += std::max(sT - k1, 0.0);
    p1 += std::max(k1 - sT, 0.0);
    c2 += std::max(sT - k2, 0.0);
    p2 += std::max(k2 - sT, 0.0);
    if (i % 2000 == 0) monteforge::test::note_case();
  }
  double parity1 = (c1 - p1) / 20000.0;
  double parity2 = (c2 - p2) / 20000.0;
  MONTE_REQUIRE(std::abs(parity1 - 0.0) < 1.5); // fwd ~100, disc~1
  MONTE_REQUIRE(std::abs(parity2 + 5.0) < 2.0); // rough

  // Stress no nan
  rng::Xoshiro256 rngs(999);
  for (int i=0; i<1000; ++i) {
    auto ps = g.simulate(rngs, 5.0, 200);
    MONTE_REQUIRE(std::isfinite(ps.s.back()));
  }
  monteforge::test::note_case();
}
} // anon
int _ = (monteforge::test::register_test("gbm_oracles", run_gbm_oracles), 0);
