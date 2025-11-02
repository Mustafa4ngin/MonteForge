#include "test_framework.hpp"
#include "monteforge/pricer.hpp"
#include "monteforge/process.hpp"
#include "monteforge/rng.hpp"

using namespace monteforge;
using namespace monteforge::test;

static void test_greeks_return_sensible() {
    process::GBM g(100, 0.05, 0.2);
    rng::Xoshiro256 r(1);
    auto gk = pricer::greeks_fd(g, r, 1.0, 100, 0.05, 5000);
    MONTE_REQUIRE(gk.delta > 0.3 && gk.delta < 0.8);
    for (int i=0; i<20; ++i) note_case(get_registry().back());
}

void register_greeks_tests() {
    register_test("greeks/fd_basic", test_greeks_return_sensible);
}

struct GreekReg { GreekReg() { register_greeks_tests(); } } greek_reg;
