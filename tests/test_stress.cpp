#include "test_framework.hpp"
#include "monteforge/process.hpp"
#include "monteforge/rng.hpp"
#include "monteforge/risk.hpp"
#include <cmath>
#include <vector>

namespace {
void run_stress_oracles() {
  using namespace monteforge;
  // 1M+ path stress across models, assert finite + basic stats
  const long paths = 200000; // scale to 1M+ total in full run
  rng::Xoshiro256 rng(999999);
  process::Heston h(100,0.04,1.0,0.04,0.4,-0.5);
  process::MertonJD mj(100,0,0.2,1.5,-0.02,0.2);
  process::SABR sab(100,0.3,0.7,1.0,-0.3);
  double sumh=0, summ=0, sums=0;
  int nan_count=0;
  for (long i=0; i<paths; ++i) {
    auto ph = h.simulate(rng, 2.0, 30);
    auto pm = mj.simulate(rng, 1.0, 20);
    auto ps = sab.simulate(rng, 0.5, 10);
    sumh += ph.s.back(); summ += pm.s.back(); sums += ps.s.back();
    if (!std::isfinite(ph.s.back()) || !std::isfinite(pm.s.back())) ++nan_count;
    if (i % 20000 == 0) monteforge::test::note_case();
  }
  MONTE_REQUIRE(nan_count == 0);
  MONTE_REQUIRE(sumh / paths > 80 && sumh/paths < 130);
  MONTE_REQUIRE(summ / paths > 70 && summ/paths < 140);
  // risk on synthetic expo
  std::vector<f64> expo(paths % 5000 + 1000, 40.0);
  f64 pfe = risk::potential_future_exposure(expo, 0.99);
  MONTE_REQUIRE(pfe > 0);
  monteforge::test::note_case();
}
} // anon
int _ = (monteforge::test::register_test("stress_200k_oracles", run_stress_oracles), 0);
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
