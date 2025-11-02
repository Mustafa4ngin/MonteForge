#include "test_framework.hpp"
#include "monteforge/pricer.hpp"
#include "monteforge/process.hpp"
#include "monteforge/rng.hpp"

using namespace monteforge;
using namespace monteforge::test;

static void test_greeks_shape() {
    process::GBM g(100,0.05,0.2);
    rng::Pcg64 r(1);
    auto gr = pricer::greeks_fd(g, r, 1,100,0.05, 2000);
    MONTE_REQUIRE(gr.delta > 0);
    for (int i=0; i<10; ++i) note_case(get_registry().back());
}

void register_greeks_extra() { register_test("greeks/shape", test_greeks_shape); }

struct GrExtra { GrExtra() { register_greeks_extra(); } } gre_reg;
