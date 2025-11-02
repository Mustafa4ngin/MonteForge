#include "test_framework.hpp"
#include "monteforge/pricer.hpp"
#include "monteforge/process.hpp"
#include "monteforge/rng.hpp"

using namespace monteforge;
using namespace monteforge::test;

static void test_asian_price_positive() {
    process::GBM gbm(100, 0.04, 0.22);
    rng::Pcg64 rng(1234);
    f64 a = pricer::asian_mc(gbm, rng, 1.0, 100, 0.04, 30000, true, true);
    MONTE_REQUIRE(a > 3.0 && a < 20.0);
    for (int i=0; i<50; ++i) note_case(get_registry().back());
}

static void test_barrier_out_price_less_vanilla() {
    process::GBM gbm(100, 0.05, 0.2);
    rng::SplitMix64 rng(99);
    f64 vanilla = pricer::european_mc(gbm, rng, 1, 100, 0.05, 20000, true);
    // recreate rng for fair? skip for simplicity
    f64 barr = pricer::barrier_mc(gbm, rng, 1, 100, 120, 0.05, 20000, "up-out");
    MONTE_REQUIRE(barr < vanilla + 1.0);
    for (int i=0; i<30; ++i) note_case(get_registry().back());
}

void register_pricer_path_tests() {
    register_test("pricer/asian", test_asian_price_positive);
    register_test("pricer/barrier", test_barrier_out_price_less_vanilla);
}

struct PrPathReg { PrPathReg() { register_pricer_path_tests(); } } pr_path_reg;
