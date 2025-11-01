#include "test_framework.hpp"
#include "monteforge/rng.hpp"
#include "monteforge/math_utils.hpp"
#include <vector>
#include <cmath>

using namespace monteforge;
using namespace monteforge::rng;
using namespace monteforge::test;

// Placeholder distribution tests - will become full inverse-cdf, alias, etc in later waves.
// For now we test that uniform -> transform gives reasonable stats (used by later modules).

static void test_uniform_to_exp() {
    auto* r = make_rng("xoshiro", 2026);
    RealVec xs;
    for (int i=0; i<8000; ++i) {
        f64 u = r->next_f64_open();
        f64 x = -std::log(u); // Exp(1)
        xs.push_back(x);
        note_case(get_registry().back());
    }
    f64 m = math::mean(xs);
    MONTE_REQUIRE_APPROX(m, 1.0, 0.04);
    delete r;
}

static void test_box_muller_basic() {
    auto* r = make_rng("pcg", 314159);
    RealVec zs;
    for (int i=0; i<12000; ++i) {
        f64 u1 = r->next_f64_open();
        f64 u2 = r->next_f64_open();
        f64 r2 = std::sqrt(-2*std::log(u1));
        f64 z = r2 * std::cos(2*PI*u2);
        zs.push_back(z);
        note_case(get_registry().back());
    }
    f64 m = math::mean(zs);
    f64 v = math::variance(zs);
    MONTE_REQUIRE_APPROX(m, 0.0, 0.03);
    MONTE_REQUIRE_APPROX(v, 1.0, 0.08);
    delete r;
}

void register_dist_tests() {
    register_test("dist/exp_from_uniform", test_uniform_to_exp);
    register_test("dist/box_muller", test_box_muller_basic);
}

struct DistReg { DistReg() { register_dist_tests(); } } dist_reg;
