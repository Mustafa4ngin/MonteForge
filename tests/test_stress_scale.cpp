#include "test_framework.hpp"
#include "monteforge/rng.hpp"
#include "monteforge/math_utils.hpp"

using namespace monteforge;
using namespace monteforge::test;

static void test_1M_samples_mean() {
    auto* r = monteforge::rng::make_rng("xoshiro", 0xBADF00D);
    f64 s = 0;
    long N = 1000000;
    for (long i=0; i<N; ++i) {
        s += r->next_f64();
        if (i % 50000 == 0) note_case(get_registry().back());
    }
    f64 m = s / N;
    MONTE_REQUIRE_APPROX(m, 0.5, 0.002);
    delete r;
}

void register_stress_scale_tests() {
    register_test("stress/1M_mean", test_1M_samples_mean);
}

struct StressScaleReg { StressScaleReg() { register_stress_scale_tests(); } } ss_reg;
