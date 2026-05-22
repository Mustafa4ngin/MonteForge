#include "test_framework.hpp"
#include "monteforge/qmc.hpp"
#include "monteforge/rng.hpp"
#include <cmath>
#include <vector>

namespace {
void run_qmc_oracles() {
  using namespace monteforge;
  auto seq = qmc::sobol_sequence(4, 1024);
  MONTE_REQUIRE(seq.size() > 100);
  double s = 0; for (auto x : seq) s += x;
  MONTE_REQUIRE(s / seq.size() > 0.3 && s / seq.size() < 0.7);
  auto hal = qmc::halton_sequence(3, 512);
  MONTE_REQUIRE(hal.size() > 100);
  monteforge::test::note_case();
  qmc::Halton ht(2, 0);
  double ss = 0; for (int i=0; i<200; ++i) ss += ht.next(0);
  MONTE_REQUIRE(ss / 200 > 0.3 && ss/200 < 0.7);
  monteforge::test::note_case();
}
} // anon
int _ = (monteforge::test::register_test("qmc_oracles", run_qmc_oracles), 0);
