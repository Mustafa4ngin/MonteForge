#include "test_framework.hpp"
#include "monteforge/rng.hpp"
#include "monteforge/math_utils.hpp"
#include <cmath>

using namespace monteforge;
using namespace monteforge::rng;
using namespace monteforge::test;

static void test_pi_estimation() {
    auto* r = make_rng("xoshiro", 1729);
    long inside = 0;
    long N = 200000;
    for (long i=0; i<N; ++i) {
        f64 x = r->next_f64() * 2 - 1;
        f64 y = r->next_f64() * 2 - 1;
        if (x*x + y*y <= 1.0) ++inside;
        if (i % 1000 == 0) note_case(get_registry().back());
    }
    f64 pi_est = 4.0 * inside / N;
    MONTE_REQUIRE_APPROX(pi_est, PI, 0.015);
    delete r;
}

static void test_mean_convergence() {
    auto* r = make_rng("philox", 0xCAFE);
    f64 sum = 0;
    long N = 50000;
    for (long i=0; i<N; ++i) {
        sum += r->next_f64();
    }
    f64 m = sum / N;
    MONTE_REQUIRE_APPROX(m, 0.5, 0.01);
    delete r;
}

void register_mc_tests() {
    register_test("mc/pi", test_pi_estimation);
    register_test("mc/mean", test_mean_convergence);
}

struct MCReg { MCReg() { register_mc_tests(); } } mc_reg;
