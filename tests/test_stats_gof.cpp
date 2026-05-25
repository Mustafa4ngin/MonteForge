#include "test_framework.hpp"
#include "monteforge/stats.hpp"
#include "monteforge/rng.hpp"
#include "monteforge/math_utils.hpp"
#include <vector>
#include <cmath>

namespace {
void run_stats_gof_oracles() {
  using namespace monteforge;
  rng::Xoshiro256 rng(42);
  std::vector<f64> normals(5000);
  for (auto& x : normals) x = math::norm_icdf(rng.next_f64_open());
  f64 jb = stats::jarque_bera(normals);
  MONTE_REQUIRE(jb < 20.0);
  f64 ad = stats::anderson_darling(normals);
  MONTE_REQUIRE(ad > 0.0);
  auto ess = stats::ess_ar1(normals);
  MONTE_REQUIRE(ess > 100 && ess < 6000);
  monteforge::test::note_case();
}
void run_more_stats_gof_oracles() {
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
int _ = (monteforge::test::register_test("stats_gof_oracles", run_stats_gof_oracles), 0);
int __more_gof = (monteforge::test::register_test("more_stats_gof_oracles", run_more_stats_gof_oracles), 0);
