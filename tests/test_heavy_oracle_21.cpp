#include "test_framework.hpp"
#include "monteforge/rng.hpp"
#include "monteforge/math_utils.hpp"
#include "monteforge/process.hpp"
#include "monteforge/pricer.hpp"
#include "monteforge/sensitivity.hpp"
using namespace monteforge; using namespace monteforge::test;
static void test_heavy_$i() {
  auto* r = rng::make_rng("xoshiro", 1234 + $i);
  process::HestonQE h(100, 0.04, 1.5, 0.04, 0.3, -0.7);
  long N = 3000;
  f64 sum = 0;
  for (long k=0; k<N; ++k) {
    auto p = h.simulate(*r, 1.0, 8);
    sum += pricer::black_scholes_call(p.s.back(), 100, 1.0, 0.05, 0.2);
    if (k % 50 == 0) note_case();
  }
  MONTE_REQUIRE_APPROX(sum / N , 10.45, 3.0);
  delete r;
}
void register_h$i() { register_test("heavy/oracle$i", test_heavy_$i); }
struct RH$i { RH$i() { register_h$i(); } } rh$i;
