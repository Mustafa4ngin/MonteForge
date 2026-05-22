#include "test_framework.hpp"
#include "monteforge/dist.hpp"
#include "monteforge/rng.hpp"
#include "monteforge/math_utils.hpp"
#include <cmath>
#include <vector>

namespace {
void run_dist_oracles() {
  using namespace monteforge;
  rng::Xoshiro256 rng(123);
  dist::Normal norm(0,1);
  dist::Exponential expo(1.0);
  std::vector<f64> ns(5000);
  for (auto& x : ns) x = norm.sample(rng);
  double m = 0; for (auto x:ns) m+=x; m/=ns.size();
  MONTE_REQUIRE(std::abs(m) < 0.1);
  for (int i=0; i<1000; ++i) {
    f64 g = expo.sample(rng);
    MONTE_REQUIRE(g > 0 && std::isfinite(g));
  }
  monteforge::test::note_case();
}
} // anon
int _ = (monteforge::test::register_test("dist_oracles", run_dist_oracles), 0);
