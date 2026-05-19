#include "test_framework.hpp"
#include "monteforge/process.hpp"
#include "monteforge/rng.hpp"
#include "monteforge/types.hpp"
namespace { void run_multi() {
  using namespace monteforge; rng::Rng rng(99); RealVec s0={100}, mu={0.05}, sig={0.2}; std::vector<std::vector<f64>> corr={{1}};
  process::MultiAssetGBM m(s0, mu, sig, corr);
  auto p = m.simulate(rng, 1.0, 50);
  MONTE_REQUIRE(p.s.back() > 80 && p.s.back() < 130);
} int _ = (monteforge::test::monteforge::test::monteforge::test::monteforge::test::monteforge::test::monteforge::test::monteforge::test::monteforge::test::monteforge::test::monteforge::test::monteforge::test::monteforge::test::monteforge::test::monteforge::test::monteforge::test::monteforge::test::monteforge::test::monteforge::test::monteforge::test::monteforge::test::monteforge::test::monteforge::test::monteforge::test::monteforge::test::monteforge::test::monteforge::test::monteforge::test::monteforge::test::monteforge::test::monteforge::test::monteforge::test::monteforge::test::monteforge::test::monteforge::test::monteforge::test::monteforge::test::monteforge::test::monteforge::test::monteforge::test::register_test("multiasset_oracles", run_multi), 0); }
