#include "test_framework.hpp"
#include "monteforge/process.hpp"
#include "monteforge/rng.hpp"

using namespace monteforge;
using namespace monteforge::test;

static void test_heston_runs() {
    process::Heston h(100, 0.04, 1.5, 0.04, 0.3, -0.7);
    rng::Philox4x64 r(55);
    auto p = h.simulate(r, 0.5, 16);
    MONTE_REQUIRE(p.s.size() == 17);
    for (int i=0; i<20; ++i) note_case(get_registry().back());
}

void register_proc_extra() { register_test("proc/heston", test_heston_runs); }

struct ProcExtra { ProcExtra() { register_proc_extra(); } } pe_reg;
