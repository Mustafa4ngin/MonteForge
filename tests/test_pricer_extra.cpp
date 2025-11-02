#include "test_framework.hpp"
#include "monteforge/pricer.hpp"
#include "monteforge/process.hpp"
#include "monteforge/rng.hpp"

using namespace monteforge;
using namespace monteforge::test;

static void test_lookback_positive() {
    process::GBM g(100,0.05,0.2);
    rng::Xoshiro256 r(77);
    f64 lb = pricer::lookback_mc(g, r, 1, 0.05, 8000, true);
    MONTE_REQUIRE(lb > 5);
    for (int i=0; i<20; ++i) note_case(get_registry().back());
}

void register_pricer_extra() { register_test("pricer/lookback", test_lookback_positive); }

struct PrExtraReg { PrExtraReg() { register_pricer_extra(); } } pre_reg;
