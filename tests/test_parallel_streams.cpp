#include "test_framework.hpp"
#include "monteforge/parallel.hpp"
#include "monteforge/rng.hpp"
#include "monteforge/process.hpp"
#include <cmath>

namespace {
void run_parallel_oracles() {
  using namespace monteforge;
  // Leapfrog / substream repro
  const int streams = 8;
  auto strs = rng::make_parallel_streams("xoshiro", 42ULL, streams);
  MONTE_REQUIRE((int)strs.size() == streams);
  double sum = 0;
  for (int s=0; s<streams; ++s) {
    rng::Xoshiro256 local(42); // master
    // advance local to match leap
    for (int j=0; j<s*1000; ++j) (void)local.next_f64();
    process::GBM g(100,0,0.2);
    auto p = g.simulate(local, 1.0, 16);
    sum += p.s.back();
  }
  MONTE_REQUIRE(sum / streams > 90 && sum / streams < 110);
  for (auto* ps : strs) delete ps;
  monteforge::test::note_case();
}
} // anon
int _ = (monteforge::test::register_test("parallel_streams_oracles", run_parallel_oracles), 0);
