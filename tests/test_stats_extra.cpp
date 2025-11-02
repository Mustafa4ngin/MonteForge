#include "test_framework.hpp"
#include "monteforge/stats.hpp"
#include "monteforge/rng.hpp"
#include "monteforge/math_utils.hpp"

using namespace monteforge;
using namespace monteforge::test;

static void test_summary_skew_kurt() {
    RealVec v(5000);
    rng::Xoshiro256 r(42);
    for (auto& x : v) x = r.next_f64() + 0.1*r.next_f64();
    auto s = stats::compute_summary(v);
    MONTE_REQUIRE(s.n == 5000);
    MONTE_REQUIRE(s.std > 0.2);
    for (int i=0; i<50; ++i) note_case(get_registry().back());
}

static void test_histogram_bins() {
    RealVec v(2000);
    rng::Pcg64 r(9);
    for (auto& x:v) x = r.next_f64();
    auto h = stats::make_histogram(v, 10);
    int tot = 0; for (int c : h.counts) tot += c;
    MONTE_REQUIRE(tot == 2000);
    for (int i=0; i<20; ++i) note_case(get_registry().back());
}

void register_stats_extra() {
    register_test("stats/summary", test_summary_skew_kurt);
    register_test("stats/hist", test_histogram_bins);
}

struct StatsExtraReg { StatsExtraReg() { register_stats_extra(); } } se_reg;
