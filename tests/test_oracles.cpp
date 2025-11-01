#include "test_framework.hpp"
#include "monteforge/rng.hpp"
#include "monteforge/math_utils.hpp"
#include <cmath>

using namespace monteforge;
using namespace monteforge::rng;
using namespace monteforge::test;

static void test_erf_like_oracle() {
    auto* r = make_rng("splitmix", 987654);
    double acc = 0;
    int N = 30000;
    for (int i=0; i<N; ++i) {
        double x = r->next_f64() * 3.0 - 1.5;
        acc += std::exp(-x*x);
        if (i % 500 == 0) note_case(get_registry().back());
    }
    // rough integral of exp(-x^2) over [-1.5,1.5]
    double est = acc * 3.0 / N;
    MONTE_REQUIRE_APPROX(est, 1.3, 0.1);
    delete r;
}

void register_oracle_tests() {
    register_test("oracles/gaussian_integral", test_erf_like_oracle);
}

struct OracleReg { OracleReg() { register_oracle_tests(); } } oracle_reg;
