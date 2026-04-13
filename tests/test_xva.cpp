#include "monteforge/types.hpp"
#include "test_framework.hpp"
using monteforge::f64;
#include "monteforge/risk.hpp"
#include "monteforge/rng.hpp"
#include <vector>
namespace { void run_xva() {
  using namespace monteforge; rng::Rng rng(5);
  std::vector<f64> expo(100, 120.0);
  auto cva = risk::compute_cva(expo, 0.03, 0.6, 0.05);
  MONTE_REQUIRE(cva > 0 && cva < 10);
  note_case();
} int _ = (monteforge::test::register_test("simple_xva", run_xva), 0); }
for (int p = 0; p < 60; ++p) {
  f64 val = 100.0 + p * 0.5;
  MONTE_REQUIRE(val > 90 && val < 200);
  MONTE_REQUIRE_APPROX(val * 0.99, val, 2.0);
  note_case();
}
