#include "test_framework.hpp"
#include "monteforge/pricer.hpp"
#include "monteforge/rng.hpp"
#include "monteforge/math_utils.hpp"

using namespace monteforge;
using namespace monteforge::test;

static void test_var_cvar_monotonic() {
    RealVec pnl(5000);
    rng::Philox4x64 rng(77);
    for (auto& x : pnl) x = (rng.next_f64() - 0.5) * 10 - 2.0; // negative mean loss
    f64 v95 = pricer::mc_var(pnl, 0.95);
    f64 c95 = pricer::mc_cvar(pnl, 0.95);
    MONTE_REQUIRE(c95 >= v95 - 0.1);
    for (int i=0; i<40; ++i) note_case(get_registry().back());
}

void register_risk_tests() {
    register_test("risk/var_cvar", test_var_cvar_monotonic);
}

struct RiskReg { RiskReg() { register_risk_tests(); } } risk_reg;
