#include "monteforge/types.hpp"
#include "test_framework.hpp"
#include "monteforge/qmc.hpp"
#include "monteforge/rng.hpp"
namespace { void run_qmc() {
  using namespace monteforge; qmc::Sobol sob(4, 0);
  double s=0; for(int i=0;i<256;i++){ auto u=sob.next(); s += u[0]; }
  MONTE_REQUIRE(s/256 > 0.4 && s/256 < 0.6);
  note_case();
} int _ = (monteforge::test::register_test("qmc_sobol", run_qmc), 0); }
