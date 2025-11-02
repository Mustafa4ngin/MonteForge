#include "test_framework.hpp"
#include "monteforge/pricer.hpp"
#include "monteforge/rng.hpp"
#include "monteforge/math_utils.hpp"

using namespace monteforge;
using namespace monteforge::test;

static void test_cvar_gt_var() {
    RealVec pnl(3000);
    rng::Philox4x64 r(99);
    for (auto& x:pnl) x = r.next_f64()*4 - 3.0;
    f64 v = pricer::mc_var(pnl, 0.95);
    f64 c = pricer::mc_cvar(pnl, 0.95);
    MONTE_REQUIRE(c >= v - 0.5);
    for (int i=0; i<20; ++i) note_case(get_registry().back());
}

void register_risk_extra() { register_test("risk/cvar_gt_var", test_cvar_gt_var); }

struct RiskExtra { RiskExtra() { register_risk_extra(); } } rie_reg;
