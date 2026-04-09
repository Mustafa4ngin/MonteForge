#include "monteforge/types.hpp"
#include "test_framework.hpp"
#include "monteforge/process.hpp"
#include "monteforge/rng.hpp"
#include <functional>
#include <cmath>
namespace { void run_lv() {
  using namespace monteforge; rng::Rng rng(99);
  auto sig = [](f64 S, f64 t){ return 0.2 + 0.1*std::sin(S/50 + t); };
  process::LocalVol lv(100, sig);
  double sum=0; int N=1000;
  for(int i=0;i<N;i++){ auto p=lv.simulate(rng,1.0,30); sum+=p.s.back(); }
  MONTE_REQUIRE(sum/N > 70 && sum/N < 140);
  auto v = lv.simulate_variance_path(rng,0.5,20);
  MONTE_REQUIRE(v.size()==21);
  note_case();
} int _ = (monteforge::test::register_test("localvol_euler", run_lv), 0); }
