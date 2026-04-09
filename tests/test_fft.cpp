#include "monteforge/types.hpp"
#include "test_framework.hpp"
using monteforge::f64;
#include "monteforge/pricer.hpp"
#include "monteforge/rng.hpp"
#include <vector>
#include <cmath>
namespace { void run_fft() {
  using namespace monteforge; std::vector<f64> ks = {90,100,110};
  auto ps = pricer::carr_madan_call_prices(100, 0.0, 1.0, ks, 0.04, 1.5, 0.04, 0.2, -0.6);
  MONTE_REQUIRE(ps.size() >= 3);
  MONTE_REQUIRE(ps[1] > 0);
  note_case();
} int _ = (monteforge::test::register_test("fft_carr_madan", run_fft), 0); }
