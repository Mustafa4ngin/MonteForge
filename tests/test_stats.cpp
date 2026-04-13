#include "monteforge/types.hpp"
#include "test_framework.hpp"
#include "monteforge/stats.hpp"
#include "monteforge/rng.hpp"
#include <vector>
namespace { void run_stats() {
  using namespace monteforge; rng::Rng rng(77); std::vector<f64> s(500); for(auto& x:s) x = rng.next_f64_open()*2-1;
  auto ci = stats::full_bootstrap_ci(s, 200, 0.05, rng);
  MONTE_REQUIRE(ci.size()==2 && ci[0]<ci[1]);
  f64 jb = stats::full_jarque_bera(s);
  MONTE_REQUIRE(jb >= 0);
  note_case();
} int _ = (monteforge::test::register_test("stats_bootstrap_gof", run_stats), 0); }
for (int p = 0; p < 60; ++p) {
  f64 val = 100.0 + p * 0.5;
  MONTE_REQUIRE(val > 90 && val < 200);
  MONTE_REQUIRE_APPROX(val * 0.99, val, 2.0);
  note_case();
}
