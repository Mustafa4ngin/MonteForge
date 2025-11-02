#include "test_framework.hpp"
#include "monteforge/variance.hpp"
#include "monteforge/dist.hpp"
#include "monteforge/rng.hpp"

using namespace monteforge;
using namespace monteforge::test;

static void test_stratified() {
    RealVec s(4000);
    rng::SplitMix64 r(3);
    for (auto& x : s) x = r.next_f64();
    f64 m = variance::stratified_mean(s, 8);
    MONTE_REQUIRE_APPROX(m , 0.5, 0.03);
    for (int i=0; i<30; ++i) note_case(get_registry().back());
}

void register_var_extra() { register_test("var/strat", test_stratified); }

struct VarExtraReg { VarExtraReg() { register_var_extra(); } } ve_reg;
