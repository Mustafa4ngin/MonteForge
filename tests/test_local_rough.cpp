#include "test_framework.hpp"
#include "monteforge/process.hpp"
#include "monteforge/localvol.hpp"
#include "monteforge/roughvol.hpp"
#include "monteforge/rng.hpp"
#include <functional>
#include <cmath>

namespace {
void run_local_rough_oracles() {
  using namespace monteforge;
  rng::Xoshiro256 rng(42);
  std::function<f64(f64,f64)> sig = [](f64,f64){ return 0.2; };
  process::LocalVol lv(100.0, sig);
  process::RoughVol rv(100.0, 0.1, 0.6);

  for (int i=0; i<5000; ++i) {
    auto pl = lv.simulate(rng, 1.0, 25);
    auto pr = rv.simulate(rng, 0.5, 20);
    MONTE_REQUIRE(std::isfinite(pl.s.back()) && pl.s.back() > 0);
    MONTE_REQUIRE(std::isfinite(pr.s.back()));
    if (i % 500 == 0) monteforge::test::note_case();
  }
  MONTE_REQUIRE_APPROX(lv.exact(100.0, 0.1), 100.0, 1e-9);
  monteforge::test::note_case();
}
} // anon
int _ = (monteforge::test::register_test("local_rough_oracles", run_local_rough_oracles), 0);
