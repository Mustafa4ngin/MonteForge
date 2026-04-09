#include "monteforge/types.hpp"
#include "test_framework.hpp"
#include "monteforge/process.hpp"
#include "monteforge/rng.hpp"
#include <cmath>
namespace { void run_merton() {
  using namespace monteforge; rng::Rng rng(42);
  process::MertonJD m(100, 0.05, 0.2, 0.3, -0.05, 0.15);
  double sum=0; int N=1500;
  for(int i=0;i<N;i++){ auto p=m.simulate(rng,1.0,50); sum+=p.s.back(); }
  double mS = sum/N; MONTE_REQUIRE(mS>90 && mS<115);
  double ej = m.expected_jumps(2.0);
  MONTE_REQUIRE_APPROX(ej, 0.6, 1e-12);
  MONTE_REQUIRE_APPROX(m.exact(100,0.1),100.0,1e-9);
  note_case();
} int _ = (monteforge::test::register_test("merton_jumps", run_merton), 0); }
