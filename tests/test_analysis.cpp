#include "test_framework.hpp"
#include "monteforge/analysis.hpp"
#include "monteforge/rng.hpp"
#include "monteforge/math_utils.hpp"

using namespace monteforge;
using namespace monteforge::test;

static void test_convergence_rate() {
    RealVec means;
    rng::Pcg64 r(1);
    for (int b=0; b<16; ++b) {
        f64 s = 0;
        for (int i=0; i<2000; ++i) s += r.next_f64();
        means.push_back(s/2000);
    }
    f64 v = math::variance(means);
    MONTE_REQUIRE(v < 0.01);
    for (int i=0; i<20; ++i) note_case(get_registry().back());
}

void register_analysis_tests() {
    register_test("analysis/convergence", test_convergence_rate);
}

struct AnaReg { AnaReg() { register_analysis_tests(); } } ana_reg;
