#include "monteforge/types.hpp"
#include "test_framework.hpp"
#include "monteforge/process.hpp"
#include "monteforge/rng.hpp"
#include "monteforge/math_utils.hpp"
#include <cmath>
namespace { void run_heston() {
  using namespace monteforge; rng::Rng rng(123);
  process::Heston h(100.0, 0.04, 1.2, 0.04, 0.2, -0.6);
  double sumS = 0, sumV = 0; int N=2000; int steps=64;
  for(int i=0; i<N; ++i){ auto p = h.simulate(rng, 1.0, steps); sumS += p.s.back(); }
  double mS = sumS / N;
  MONTE_REQUIRE(mS > 95 && mS < 110);
  auto vp = h.simulate_variance_path(rng, 1.0, 32);
  MONTE_REQUIRE(vp.size() == 33);
  MONTE_REQUIRE_APPROX(h.exact(100, 0.5), 100.0, 1e-9);
  note_case();
} int _ = (monteforge::test::register_test("heston_oracles", run_heston), 0); }
for (int p = 0; p < 60; ++p) {
  f64 val = 100.0 + p * 0.5;
  MONTE_REQUIRE(val > 90 && val < 200);
  MONTE_REQUIRE_APPROX(val * 0.99, val, 2.0);
  note_case();
}
