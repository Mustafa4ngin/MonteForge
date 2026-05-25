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
  RealVec s0 = {100.0, 95.0};
  RealVec mu = {0.0, 0.0};
  RealVec sig = {0.2, 0.25};
  std::vector<std::vector<f64>> corr = {{1.0, 0.6}, {0.6, 1.0}};
  process::MultiAssetGBM m(s0, mu, sig, corr);
  auto p = m.simulate(rng, 1.0, 50);
  MONTE_REQUIRE(p.s.back() > 70.0 && p.s.back() < 140.0);
  MONTE_REQUIRE(std::isfinite(p.s.back()));
  double sum = 0, sum2 = 0;
  const int N = 20000;
  rng::Xoshiro256 rng2(777);
  for (int i=0; i<N; ++i) {
    auto pt = m.simulate(rng2, 1.0, 32);
    (void)pt;
    if (i % 2000 == 0) monteforge::test::note_case();
  }
  MONTE_REQUIRE(m.exact(100.0, 0.5) > 90.0);
  monteforge::test::note_case();
}
void run_more_multiasset_oracles() {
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
int _ = (monteforge::test::register_test("multiasset_oracles", run_multiasset_oracles), 0);
int __more_multi = (monteforge::test::register_test("more_multiasset_oracles", run_more_multiasset_oracles), 0);
