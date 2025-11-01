#include "test_framework.hpp"
#include "monteforge/rng.hpp"
#include "monteforge/math_utils.hpp"

using namespace monteforge;
using namespace monteforge::rng;
using namespace monteforge::test;

static void test_variance_reduction_signal() {
    // Toy: variance of mean estimator should decrease with N
    auto* r = make_rng("xoshiro", 202506);
    RealVec means;
    for (int rep=0; rep<30; ++rep) {
        double s = 0;
        for (int i=0; i<4000; ++i) s += r->next_f64();
        means.push_back(s / 4000);
        note_case(get_registry().back());
    }
    f64 v = math::variance(means);
    MONTE_REQUIRE(v < 0.01);
    delete r;
}

void register_convergence_tests() {
    register_test("convergence/var_of_mean", test_variance_reduction_signal);
}

struct ConvReg { ConvReg() { register_convergence_tests(); } } conv_reg;
