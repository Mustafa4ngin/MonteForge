#include "test_framework.hpp"
#include "monteforge/analysis.hpp"
#include "monteforge/rng.hpp"
#include "monteforge/process.hpp"
#include <cmath>
#include <vector>

namespace {
void run_convergence_oracles() {
  using namespace monteforge;
  rng::Xoshiro256 rng(1);
  std::vector<f64> errs; std::vector<f64> hs;
  for (int s=4; s<=64; s*=2) {
    double sum=0; int M=2000;
    process::GBM g(100,0,0.2);
    for (int i=0; i<M; ++i) {
      auto p = g.simulate(rng, 1.0, s);
      sum += p.s.back();
    }
    double bias = std::abs(sum/M - 100.0);
    errs.push_back(bias + 1e-9);
    hs.push_back(1.0 / s);
    monteforge::test::note_case();
  }
  if (errs.size() >= 2) {
    double rate = std::log(errs.back()/errs[errs.size()-2]) / std::log(hs.back()/hs[hs.size()-2]);
    MONTE_REQUIRE(rate > -1.0 && rate < 2.0);
  }
  monteforge::test::note_case();
}
} // anon
int _ = (monteforge::test::register_test("convergence_oracles", run_convergence_oracles), 0);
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
