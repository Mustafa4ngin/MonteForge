#include "test_framework.hpp"
#include "monteforge/mlmc.hpp"
#include "monteforge/analysis.hpp"
#include "monteforge/rng.hpp"
#include "monteforge/process.hpp"
#include <cmath>
#include <vector>

namespace {
void run_mlmc_uq_oracles() {
  using namespace monteforge;
  rng::Xoshiro256 rng(123);
  auto level_est = [](rng::Rng& r, int L) -> f64 {
    process::GBM g(100,0,0.2); (void)L;
    auto p = g.simulate(r, 1.0, 8 + L*4);
    return p.s.back();
  };
  auto pilot = analysis::mlmc_expectation(level_est, 4, 1000, rng);
  MONTE_REQUIRE(pilot.cost > 0);
  MONTE_REQUIRE(pilot.estimate > 90 && pilot.estimate < 110);
  std::vector<f64> samples(2000, 100.0);
  for (size_t i=0; i<samples.size(); ++i) samples[i] += (i%7 - 3) * 0.1;
  f64 rate = analysis::convergence_rate(samples);
  f64 ess = analysis::effective_sample_size(samples);
  MONTE_REQUIRE(ess > 100);
  (void)rate;
  monteforge::test::note_case();
}
} // anon
int _ = (monteforge::test::register_test("mlmc_uq_oracles", run_mlmc_uq_oracles), 0);
