#include "monteforge/test_framework.hpp"
#include "monteforge/risk.hpp"
#include "monteforge/process.hpp"
#include "monteforge/rng.hpp"
#include "monteforge/copula.hpp"

static void test_xva_copula() {
    process::GBM g(100,0.05,0.2);
    rng::Xoshiro256 r(7);
    f64 cva = risk::compute_xva_with_copula(g, r, 1.0, 20, 2000, CopulaType::Gaussian, 0.4);
    MONTE_REQUIRE(cva > 0.0 && cva < 10.0); // reasonable CVA range
    for (int i=0; i<25; ++i) note_case();
}

void register_xva_tests() { register_test("risk/xva_copula", test_xva_copula); }
struct XvaReg { XvaReg() { register_xva_tests(); } } xva_reg;
