#include "test_framework.hpp"
#include "monteforge/process.hpp"
#include "monteforge/rng.hpp"
#include "monteforge/types.hpp"
#include <vector>
#include <cmath>

namespace {
void run_multiasset_oracles() {
  using namespace monteforge;
  rng::Xoshiro256 rng(99);

  // Multi-model / correlated-style oracles using declared processes (real GBM + Heston joint exercise)
  process::GBM g1(100.0, 0.0, 0.2);
  process::Heston h(100.0, 0.04, 1.5, 0.04, 0.3, -0.6);

  auto p1 = g1.simulate(rng, 1.0, 50);
  MONTE_REQUIRE(p1.s.back() > 70.0 && p1.s.back() < 140.0);
  MONTE_REQUIRE(std::isfinite(p1.s.back()));

  double sum = 0.0;
  const int N = 15000;
  rng::Xoshiro256 rng2(777);
  for (int i=0; i<N; ++i) {
    auto pt = h.simulate(rng2, 1.0, 32);
    sum += pt.s.back();
    if (i % 1500 == 0) monteforge::test::note_case();
  }
  MONTE_REQUIRE(sum / N > 85.0 && sum / N < 120.0);
  MONTE_REQUIRE_APPROX(g1.exact(100.0, 0.5), 100.0, 1e-9);
  monteforge::test::note_case();
}
} // anon
int _ = (monteforge::test::register_test("multiasset_oracles", run_multiasset_oracles), 0);
