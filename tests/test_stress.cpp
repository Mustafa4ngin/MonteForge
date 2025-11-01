#include "test_framework.hpp"
#include "monteforge/rng.hpp"

using namespace monteforge;
using namespace monteforge::rng;
using namespace monteforge::test;

static void test_large_sample_no_crash() {
    auto* r = make_rng("pcg", 1);
    u64 x = 0;
    for (int i=0; i<200000; ++i) {
        x ^= r->next_u64();
        if (i % 20000 == 0) note_case(get_registry().back());
    }
    MONTE_REQUIRE(x != 0); // almost certain
    delete r;
}

void register_stress_tests() {
    register_test("stress/large_sample", test_large_sample_no_crash);
}

struct StressReg { StressReg() { register_stress_tests(); } } stress_reg;
