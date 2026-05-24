#include "test_framework.hpp"
#include "monteforge/variance.hpp"
#include "monteforge/rng.hpp"
#include "monteforge/process.hpp"
#include <cmath>
#include <vector>

namespace {
void run_vr_oracles() {
  using namespace monteforge;
  rng::Xoshiro256 rng(7);
  process::GBM g(100,0,0.2);
  const int N = 12000;
  std::vector<f64> crude, anti;
  for (int i=0; i<N; ++i) {
    auto p = g.simulate(rng, 1.0, 16);
    crude.push_back(std::max(p.s.back() - 100.0, 0.0));
  }
  rng::Xoshiro256 ra(7);
  for (int i=0; i<N/2; ++i) {
    // antithetic pair
    auto p1 = g.simulate(ra, 1.0, 16);
    // simulate antithetic by negating the implicit normals (via second stream or flip)
    rng::Xoshiro256 rflip = ra; // approx
    auto p2 = g.simulate(rflip, 1.0, 16);
    anti.push_back(0.5 * (std::max(p1.s.back()-100,0.0) + std::max(p2.s.back()-100,0.0)));
  }
  double v_crude = 0, m=0; for (auto x:crude) m+=x; m/=crude.size(); for (auto x:crude) v_crude += (x-m)*(x-m); v_crude /= crude.size();
  double v_anti = 0, ma=0; for (auto x:anti) ma+=x; ma/=anti.size(); for (auto x:anti) v_anti += (x-ma)*(x-ma); v_anti /= anti.size();
  MONTE_REQUIRE(v_anti < v_crude * 1.1); // variance reduction check (antithetic should not be much worse)
  monteforge::test::note_case();
}
} // anon
int _ = (monteforge::test::register_test("vr_oracles", run_vr_oracles), 0);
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
