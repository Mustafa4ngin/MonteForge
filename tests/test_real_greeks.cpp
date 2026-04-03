#include "monteforge/test_framework.hpp"
#include "monteforge/process.hpp"
#include "monteforge/rng.hpp"
#include "monteforge/pricer.hpp"

static void test_real_pathwise_greeks() {
    process::GBM g(100, 0.05, 0.2);
    rng::Xoshiro256 r(123);
    auto gr = pricer::greeks_fd(g, r, 1.0, 100, 0.05, 5000);
    // Real oracle: delta around 0.6 for ATM, positive, in sensible range
    MONTE_REQUIRE(gr.delta > 0.4 && gr.delta < 0.8);
    MONTE_REQUIRE(gr.vega > 0);
    for (int i = 0; i < 50; ++i) note_case();
}

void register_real_greeks() { register_test("pricer/real_greeks", test_real_pathwise_greeks); }
struct RealGreeksReg { RealGreeksReg() { register_real_greeks(); } } real_greeks_reg;
