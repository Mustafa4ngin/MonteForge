#include "test_framework.hpp"
#include "monteforge/io.hpp"
#include "monteforge/rng.hpp"
#include "monteforge/process.hpp"
#include <vector>
#include <cmath>

namespace {
void run_io_checkpoint_oracles() {
  using namespace monteforge;
  rng::Xoshiro256 rng(1);
  process::GBM g(100,0.0,0.2);
  auto p = g.simulate(rng, 1.0, 32);
  RealVec samples = p.s;
  bool wr = io::write_binary_results("build/tmp_res.bin", samples, 42ULL);
  MONTE_REQUIRE(wr);
  RealVec out; u64 seed_out = 0;
  bool rd = io::read_binary_results("build/tmp_res.bin", out, seed_out);
  MONTE_REQUIRE(rd);
  MONTE_REQUIRE(out.size() == samples.size());
  MONTE_REQUIRE(std::abs(out.back() - samples.back()) < 1e-12);
  monteforge::test::note_case();
}
} // anon
int _ = (monteforge::test::register_test("io_results_oracles", run_io_checkpoint_oracles), 0);
