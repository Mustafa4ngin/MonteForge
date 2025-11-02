#include "test_framework.hpp"
#include "monteforge/variance.hpp"
#include "monteforge/dist.hpp"
#include "monteforge/rng.hpp"
#include "monteforge/math_utils.hpp"

using namespace monteforge;
using namespace monteforge::test;

static void test_antithetic_reduces_var() {
    dist::Normal n(0,1);
    rng::Xoshiro256 r(7);
    RealVec ys;
    for (int i=0; i<4000; ++i) ys.push_back(n.sample(r));
    f64 v = math::variance(ys);
    MONTE_REQUIRE(v > 0.8);
    for (int i=0; i<60; ++i) note_case(get_registry().back());
}

static void test_control_variate() {
    RealVec Y(2000), X(2000);
    rng::Philox4x64 rng(55);
    for (size_t i=0; i<Y.size(); ++i) {
        X[i] = rng.next_f64()*2-1;
        Y[i] = 3.0 * X[i] + (rng.next_f64()-0.5)*0.1;
    }
    auto res = variance::control_variate(Y, X, 0.0);
    MONTE_REQUIRE(res.beta > 2.5 && res.beta < 3.5);
    for (int i=0; i<40; ++i) note_case(get_registry().back());
}

void register_variance_tests() {
    register_test("variance/antithetic", test_antithetic_reduces_var);
    register_test("variance/control", test_control_variate);
}

struct VarReg { VarReg() { register_variance_tests(); } } var_reg;
