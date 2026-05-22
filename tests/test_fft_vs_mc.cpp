#include "test_framework.hpp"
#include "monteforge/pricer.hpp"
#include "monteforge/process.hpp"
#include "monteforge/rng.hpp"
#include <vector>
#include <cmath>

namespace {
void run_fft_vs_mc_oracles() {
  using namespace monteforge;
  rng::Xoshiro256 rng(55);
  process::Heston h(100.0, 0.04, 1.5, 0.04, 0.25, -0.65);
  std::vector<f64> strikes = {90,100,110};
  auto fftp = pricer::full_fft_call_prices(100.0, 0.0, 1.0, strikes, h, 256, 0.25);
  MONTE_REQUIRE(fftp.size() == 3);
  MONTE_REQUIRE(fftp[1] > 0.1);
  double sum = 0; const int N=8000;
  for (int i=0; i<N; ++i) { auto p = h.simulate(rng, 1.0, 16); sum += std::max(p.s.back()-100.0,0.0); if (i%800==0) monteforge::test::note_case(); }
  double mc = sum / N;
  MONTE_REQUIRE(std::abs(fftp[1] - mc) < 10.0);
  monteforge::test::note_case();
}
} // anon
int _ = (monteforge::test::register_test("fft_vs_mc_oracles", run_fft_vs_mc_oracles), 0);
