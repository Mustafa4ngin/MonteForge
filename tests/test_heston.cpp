#include "test_framework.hpp"
#include "monteforge/process.hpp"
#include "monteforge/rng.hpp"
#include "monteforge/math_utils.hpp"
#include <cmath>
#include <algorithm>

namespace {
void run_heston_oracles() {
  using namespace monteforge;
  rng::Xoshiro256 rng(2025);
  process::Heston h(100.0, 0.04, 1.2, 0.04, 0.3, -0.7);

  // Variance path always positive
  auto vpath = h.simulate_variance_path(rng, 1.0, 64);
  for (auto v : vpath) { MONTE_REQUIRE(v > 0.0); }
  MONTE_REQUIRE(vpath.size() == 65);

  // Many paths: terminal S reasonable, no neg
  double sum = 0, sumv = 0;
  const int N = 30000;
  rng::Xoshiro256 r2(42);
  for (int i = 0; i < N; ++i) {
    auto p = h.simulate(r2, 1.0, 50);
    double sT = p.s.back();
    sum += sT;
    sumv += vpath.back(); // last var
    MONTE_REQUIRE(std::isfinite(sT) && sT > 1.0);
    if (i % 3000 == 0) monteforge::test::note_case();
  }
  double m = sum / N;
  MONTE_REQUIRE(m > 90.0 && m < 115.0);

  // Exact mean (if model provides, often S0 here)
  MONTE_REQUIRE_APPROX(h.exact(100.0, 0.5), 100.0, 1e-9);

  // Stress long horizon
  rng::Xoshiro256 rs(12345);
  for (int i=0; i<500; ++i) {
    auto pl = h.simulate(rs, 5.0, 200);
    MONTE_REQUIRE(std::isfinite(pl.s.back()));
  }
  monteforge::test::note_case();
}
} // anon
int _ = (monteforge::test::register_test("heston_oracles", run_heston_oracles), 0);
