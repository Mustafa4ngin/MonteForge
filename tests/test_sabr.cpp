#include "monteforge/types.hpp"
#include "test_framework.hpp"
#include "monteforge/process.hpp"
#include "monteforge/rng.hpp"
#include <cmath>
namespace { void run_sabr() {
  using namespace monteforge; rng::Rng rng(7);
  process::SABR s(100, 0.2, 0.5, 0.4, -0.3);
  double sum=0; int N=1200;
  for(int i=0;i<N;i++){ auto p = s.simulate(rng, 0.5, 40); sum += p.s.back(); }
  MONTE_REQUIRE(sum/N > 80 && sum/N < 120);
  note_case();
} int _ = (monteforge::test::register_test("sabr_process", run_sabr), 0); }
