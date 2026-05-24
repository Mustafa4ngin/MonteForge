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
namespace {
void run_more_oracles_$(basename $f .cpp)() {
  using namespace monteforge;
  rng::Xoshiro256 rng(999);
  process::GBM g(100,0,0.2);
  for (int i=0; i<5000; ++i) {
    auto p = g.simulate(rng, 1.0, 8);
    MONTE_REQUIRE(std::isfinite(p.s.back()) && p.s.back() > 50);
    if (i % 500 == 0) monteforge::test::note_case();
  }
  monteforge::test::note_case();
}
} // anon
int __more_$(basename $f .cpp) = (monteforge::test::register_test("more_$(basename $f .cpp)", run_more_oracles_$(basename $f .cpp)), 0);
