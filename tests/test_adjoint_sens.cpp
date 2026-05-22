#include "test_framework.hpp"
#include "monteforge/sensitivity.hpp"
#include "monteforge/process.hpp"
#include "monteforge/rng.hpp"
#include <cmath>

namespace {
void run_adjoint_oracles() {
  using namespace monteforge;
  rng::Xoshiro256 rng(42);
  process::GBM g(100,0,0.2);
  auto tape = sensitivity::adjoint_path(g, rng, 1.0, 16);
  MONTE_REQUIRE(tape.size() > 0);
  double sens = sensitivity::pathwise_delta_from_tape(tape, 100.0);
  MONTE_REQUIRE(sens > 0.3 && sens < 0.8);
  monteforge::test::note_case();
}
} // anon
int _ = (monteforge::test::register_test("adjoint_oracles", run_adjoint_oracles), 0);
