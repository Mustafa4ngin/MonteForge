#include "monteforge/types.hpp"
#include "test_framework.hpp"
#include "monteforge/variance.hpp"
#include "monteforge/rng.hpp"
#include <vector>
namespace { void run_var() {
  using namespace monteforge; rng::Rng rng(1);
  std::vector<f64> raw(1000), anti(1000);
  for(int i=0;i<1000;i++){ f64 z=rng.next_f64_open(); raw[i]=z; anti[i]=1.0-z; }
  double vr = variance::antithetic_variance_reduction(raw, anti);
  MONTE_REQUIRE(vr > 0.5);
  note_case();
} int _ = (monteforge::test::register_test("variance_reduction", run_var), 0); }
