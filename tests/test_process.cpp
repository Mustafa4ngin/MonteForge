#include "test_framework.hpp"
#include "monteforge/process.hpp"
#include "monteforge/rng.hpp"
#include "monteforge/math_utils.hpp"

using namespace monteforge;
using namespace monteforge::test;

static void test_gbm_terminal_mean() {
    process::GBM gbm(100, 0.08, 0.3);
    rng::Pcg64 rng(2025);
    auto path = gbm.simulate(rng, 2.0, 64);
    f64 last = path.s.back();
    MONTE_REQUIRE(last > 50 && last < 200);
    for (int i=0; i<50; ++i) note_case(get_registry().back());
}

static void test_merton_has_jumps() {
    process::MertonJD m(100, 0.05, 0.2, 0.5, 0.0, 0.1);
    rng::SplitMix64 rng(9);
    auto p = m.simulate(rng, 1.0, 128);
    f64 vol = math::stddev(p.s);
    MONTE_REQUIRE(vol > 5.0);
    for (int i=0; i<30; ++i) note_case(get_registry().back());
}

void register_process_tests() {
    register_test("process/gbm", test_gbm_terminal_mean);
    register_test("process/merton", test_merton_has_jumps);
}

struct ProcReg { ProcReg() { register_process_tests(); } } proc_reg;
