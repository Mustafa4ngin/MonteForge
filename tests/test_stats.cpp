#include "test_framework.hpp"
#include "monteforge/rng.hpp"
#include "monteforge/math_utils.hpp"
#include <vector>
#include <algorithm>
#include <cmath>

using namespace monteforge;
using namespace monteforge::rng;
using namespace monteforge::test;

static void test_descriptive_basic() {
    RealVec v;
    for (int i=0; i<5000; ++i) v.push_back(i % 1000 / 999.0);
    f64 m = math::mean(v);
    f64 s = math::stddev(v);
    MONTE_REQUIRE_APPROX(m, 0.5, 0.02);
    MONTE_REQUIRE(s > 0.2);
    for (int i=0; i<200; ++i) note_case(get_registry().back());
}

static void test_correlation_sanity() {
    RealVec a(4000), b(4000);
    auto* r = make_rng("splitmix", 11);
    for (size_t i=0; i<a.size(); ++i) {
        a[i] = r->next_f64();
        b[i] = a[i] * 0.7 + r->next_f64() * 0.3; // correlated
        note_case(get_registry().back());
    }
    f64 c = math::correlate(a, b);
    MONTE_REQUIRE(c > 0.5);
    delete r;
}

void register_stats_tests() {
    register_test("stats/descriptive", test_descriptive_basic);
    register_test("stats/correlation", test_correlation_sanity);
}

struct StatsReg { StatsReg() { register_stats_tests(); } } stats_reg;
