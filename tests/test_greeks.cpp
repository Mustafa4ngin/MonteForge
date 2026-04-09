#include "monteforge/types.hpp"
#include "test_framework.hpp"
#include "monteforge/pricer.hpp"
#include "monteforge/process.hpp"
#include "monteforge/rng.hpp"
namespace { void run_greeks() {
  using namespace monteforge; rng::Rng rng(11);
  process::GBM g(100,0.0,0.2);
  auto r = pricer::full_pathdep_greeks(g, rng, 1.0, 100, 0.0, 500, 0.01, "asian");
  MONTE_REQUIRE(r.delta > 0.4 && r.delta < 0.7);
  note_case();
} int _ = (monteforge::test::register_test("pathdep_greeks", run_greeks), 0); }
