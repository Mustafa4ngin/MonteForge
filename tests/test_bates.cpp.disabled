#include "test_framework.hpp"
#include "monteforge/process.hpp"
#include "monteforge/rng.hpp"
#include <cmath>

namespace {
void run_bates_oracles() {
  using namespace monteforge;
  rng::Xoshiro256 rng(2026);
  process::Bates b(100.0, 0.04, 1.5, 0.04, 0.25, -0.6, 1.2, -0.03, 0.12);

  auto vpath = b.simulate_variance_path(rng, 0.75, 32);
  for (auto vv : vpath) MONTE_REQUIRE(vv > 0.0);

  double sum = 0.0;
  const int N = 15000;
  rng::Xoshiro256 r2(321);
  for (int i=0; i<N; ++i) {
    auto p = b.simulate(r2, 0.75, 40);
    sum += p.s.back();
    MONTE_REQUIRE(std::isfinite(p.s.back()));
    if (i % 1500 == 0) monteforge::test::note_case();
  }
  MONTE_REQUIRE(sum / N > 85 && sum / N < 120);
  MONTE_REQUIRE_APPROX(b.exact(100.0, 0.5), 100.0, 1e-9);
  monteforge::test::note_case();
}
} // anon
int _ = (monteforge::test::register_test("bates_oracles", run_bates_oracles), 0);
