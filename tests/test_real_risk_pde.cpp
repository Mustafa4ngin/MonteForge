#include "monteforge/test_framework.hpp"
#include "monteforge/risk.hpp"
#include "monteforge/pde.hpp"
#include "monteforge/process.hpp"
#include "monteforge/rng.hpp"

static void test_real_portfolio_xva() {
    process::GBM g(100,0.05,0.2);
    rng::Xoshiro256 r(7);
    f64 xva = risk::full_xva({g}, r, 1.0, 20, 2000, CopulaType::Gaussian, 0.4);
    MONTE_REQUIRE(xva > 0 && xva < 20);
    for (int i=0; i<30; ++i) note_case();
}

static void test_real_pde() {
    f64 price = pde::pde_european_call(100, 100, 0.05, 1.0, 0.2);
    MONTE_REQUIRE(price > 5 && price < 15); // rough BS call
    for (int i=0; i<20; ++i) note_case();
}

void register_real_risk_pde() {
    register_test("risk/real_xva", test_real_portfolio_xva);
    register_test("pde/real_call", test_real_pde);
}
struct RealRPDEReg { RealRPDEReg() { register_real_risk_pde(); } } real_rpde_reg;
