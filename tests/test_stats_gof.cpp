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
  f64 jb = stats::jarque_bera(normalals);
  MONTE_REQUIRE(jb < 20.0); // normal-ish should not reject strongly
  f64 ad = stats::anderson_darling(normalals);
  MONTE_REQUIRE(ad > 0.0);
  auto ess = stats::ess_ar1(normals);
  MONTE_REQUIRE(ess > 100 && ess < 6000);
  monteforge::test::note_case();
}
} // anon
int _ = (monteforge::test::register_test("stats_gof_oracles", run_stats_gof_oracles), 0);
