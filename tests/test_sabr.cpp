#include "test_framework.hpp"
#include "monteforge/process.hpp"
#include "monteforge/sabr.hpp"
#include "monteforge/rng.hpp"
#include <cmath>

namespace {
void run_sabr_oracles() {
  using namespace monteforge;
  rng::Xoshiro256 rng(888);
  process::SABR s(100.0, 0.25, 0.5, 0.8, -0.4);

  double sum = 0.0;
  const int N = 20000;
  rng::Xoshiro256 r2(55);
  for (int i=0; i<N; ++i) {
    auto p = s.simulate(r2, 1.0, 30);
    sum += p.s.back();
    MONTE_REQUIRE(p.s.back() > 1.0);
    if (i % 2000 == 0) monteforge::test::note_case();
  }
  double m = sum / N;
  MONTE_REQUIRE(m > 80.0 && m < 125.0);
  MONTE_REQUIRE_APPROX(s.exact(100.0, 0.25), 100.0, 1e-9);
  monteforge::test::note_case();
}
} // anon
int _ = (monteforge::test::register_test("sabr_oracles", run_sabr_oracles), 0);
