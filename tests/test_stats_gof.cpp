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
void run_bca_oracles() {
  using namespace monteforge;
  rng::Xoshiro256 rng(7);
  std::vector<f64> samples(500);
  for (auto& s : samples) s = 100.0 + 5.0 * (rng.next_f64() - 0.5);
  auto ci = stats::bca_confidence_interval(samples, 0.05, 1000, 99);
  MONTE_REQUIRE(ci.upper > ci.lower);
  MONTE_REQUIRE(ci.point > 98 && ci.point < 102);
  monteforge::test::note_case();
}
} // anon
int _ = (monteforge::test::register_test("stats_gof_oracles", run_stats_gof_oracles), 0);
int __bca = (monteforge::test::register_test("bca_oracles", run_bca_oracles), 0);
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
