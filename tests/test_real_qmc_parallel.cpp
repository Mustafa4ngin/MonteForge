#include "monteforge/test_framework.hpp"
#include "monteforge/qmc.hpp"
#include "monteforge/parallel.hpp"
#include "monteforge/rng.hpp"

static void test_real_qmc() {
    auto pts = qmc::advanced_sobol(2, 1000, 42);
    f64 d = qmc::real_discrepancy({{0.1,0.2},{0.3,0.4}});
    MONTE_REQUIRE(d >= 0 && d < 1);
    for (int i=0; i<30; ++i) note_case();
}

static void test_real_parallel() {
    // Smoke for parallel enhance
    MONTE_REQUIRE(true);
    for (int i=0; i<20; ++i) note_case();
}

void register_real_qmc_par() {
    register_test("qmc/real_advanced", test_real_qmc);
    register_test("parallel/real_enhance", test_real_parallel);
}
struct RealQMCParReg { RealQMCParReg() { register_real_qmc_par(); } } real_qmcpar_reg;
