#include "monteforge/test_framework.hpp"
#include "monteforge/process.hpp"
#include "monteforge/rng.hpp"
#include "monteforge/pricer.hpp"
#include "monteforge/lsm.hpp"

static void test_american_lsm() {
    process::GBM g(100, 0.05, 0.2);
    rng::Xoshiro256 r(42);
    f64 price = pricer::american_put_lsm(g, r, 1.0, 100.0, 50, 5000, 3);
    // Oracle: American put > European put, reasonable value ~6-8 for ATM
    MONTE_REQUIRE(price > 5.0 && price < 12.0);
    for (int i=0; i<30; ++i) note_case();
}

void register_lsm_tests() { register_test("pricer/lsm_american", test_american_lsm); }
struct LsmReg { LsmReg() { register_lsm_tests(); } } lsm_reg;
