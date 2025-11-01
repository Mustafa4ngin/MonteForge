#include "test_framework.hpp"
#include "monteforge/rng.hpp"
#include <vector>

using namespace monteforge;
using namespace monteforge::rng;
using namespace monteforge::test;

static void test_cross_module_seed_consistency() {
    // Ensure different named engines with same seed give different but valid streams
    auto* a = make_rng("pcg", 42);
    auto* b = make_rng("xoshiro", 42);
    std::vector<u64> va, vb;
    for (int i=0; i<1024; ++i) {
        va.push_back(a->next_u64());
        vb.push_back(b->next_u64());
        note_case(get_registry().back());
    }
    // They must differ in most positions
    int diff = 0;
    for (size_t i=0; i<va.size(); ++i) if (va[i] != vb[i]) ++diff;
    MONTE_REQUIRE(diff > 900);
    delete a; delete b;
}

void register_integration_tests() {
    register_test("integration/cross_rng", test_cross_module_seed_consistency);
}

struct IntReg { IntReg() { register_integration_tests(); } } int_reg;
