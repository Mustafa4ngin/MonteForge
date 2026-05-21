#include "test_framework.hpp"
#include "monteforge/process.hpp"
#include "monteforge/rng.hpp"
#include "monteforge/math_utils.hpp"
#include <cmath>

namespace {
void run_merton_jd_oracles() {
  using namespace monteforge;
  rng::Xoshiro256 rng(314);
  process::MertonJD m(100.0, 0.0, 0.2, 0.8, -0.05, 0.15);

  // expected_jumps ~ lambda * t
  MONTE_REQUIRE_APPROX(m.expected_jumps(1.0), 0.8, 1e-12);
  MONTE_REQUIRE_APPROX(m.expected_jumps(2.5), 2.0, 1e-9);

  // Simulate, check compensator keeps mean ~S0
  double sum = 0.0;
  const int N = 25000;
  rng::Xoshiro256 r2(99);
  int total_jumps = 0;
  for (int i=0; i<N; ++i) {
    auto p = m.simulate(r2, 1.0, 40);
    sum += p.s.back();
    // rough jump count via path variation not direct; just exercise
    if (i % 2500 == 0) monteforge::test::note_case();
  }
  double mean = sum / N;
  MONTE_REQUIRE(mean > 85.0 && mean < 115.0);

  // Exact
  MONTE_REQUIRE_APPROX(m.exact(100.0, 1.0), 100.0, 1e-9);

  // Stress with high lambda
  process::MertonJD m2(100.0, 0.0, 0.15, 3.0, 0.0, 0.1);
  rng::Xoshiro256 rs(7);
  for (int i=0; i<2000; ++i) {
    auto ps = m2.simulate(rs, 0.5, 20);
    MONTE_REQUIRE(std::isfinite(ps.s.back()));
  }
  monteforge::test::note_case();
}
} // anon
int _ = (monteforge::test::register_test("merton_jd_oracles", run_merton_jd_oracles), 0);
