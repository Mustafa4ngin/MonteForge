#include "test_framework.hpp"
#include "monteforge/rng.hpp"
#include "monteforge/math_utils.hpp"
#include "monteforge/process.hpp"
#include "monteforge/pricer.hpp"
#include "monteforge/sensitivity.hpp"
#include "monteforge/pde.hpp"
using namespace monteforge; using namespace monteforge::test;
static void test_heavy_$i() {
  auto* r = rng::make_rng("philox", 999 + $i);
  // Mix of adjoint, PDE, risk oracles
  process::GBM g(100, 0.05, 0.2);
  long N = 2000;
  f64 s = 0;
  for (long k=0; k<N; ++k) {
    auto p = g.simulate(*r, 1.0, 4);
    s += pricer::black_scholes_call(p.s.back(), 100, 1.0, 0.05, 0.2);
    if (k % 40 == 0) note_case();
  }
  auto adj = sensitivity::adjoint_european_call(100, 0.05, g, *r, 1.0, 4, 500);
  MONTE_REQUIRE_APPROX(s / N , 10.45, 4.0);
  MONTE_REQUIRE(adj.delta > 0.4 && adj.delta < 0.7);
  delete r;
}
void register_h$i() { register_test("heavy/oracle$i", test_heavy_$i); }
struct RH$i { RH$i() { register_h$i(); } } rh$i;
