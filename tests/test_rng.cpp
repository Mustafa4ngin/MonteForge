#include "test_framework.hpp"
#include "monteforge/rng.hpp"
#include "monteforge/math_utils.hpp"
#include <set>
#include <cmath>

using namespace monteforge;
using namespace monteforge::rng;
using namespace monteforge::test;

static void test_basic_uniform() {
    auto* r = make_rng("xoshiro", 0xDEADBEEFCAFEBABEULL);
    int in01 = 0;
    for (int i = 0; i < 10000; ++i) {
        f64 u = r->next_f64();
        MONTE_REQUIRE(u >= 0.0 && u < 1.0);
        if (u > 0.0 && u < 1.0) in01++;
        note_case(get_registry().back());
    }
    MONTE_REQUIRE(in01 > 9000);
    delete r;
}

static void test_different_engines_independent() {
    auto* r1 = make_rng("pcg", 123);
    auto* r2 = make_rng("philox", 123);
    std::set<u64> s;
    for (int i=0; i<5000; ++i) {
        u64 a = r1->next_u64();
        u64 b = r2->next_u64();
        s.insert(a);
        s.insert(b);
        note_case(get_registry().back());
    }
    // very unlikely total collision across good engines
    MONTE_REQUIRE(s.size() > 9900);
    delete r1; delete r2;
}

static void test_reproducibility() {
    auto* r1 = make_rng("xoshiro", 999);
    auto* r2 = make_rng("xoshiro", 999);
    for (int i=0; i<2000; ++i) {
        MONTE_REQUIRE(r1->next_u64() == r2->next_u64());
        note_case(get_registry().back());
    }
    delete r1; delete r2;
}

static void test_jump_affects_stream() {
    auto* r1 = make_rng("splitmix", 42);
    auto* r2 = make_rng("splitmix", 42);
    r2->jump(100000);
    u64 a = r1->next_u64();
    u64 b = r2->next_u64();
    MONTE_REQUIRE(a != b);
    delete r1; delete r2;
}

static void test_clone_independent() {
    auto* r = make_rng("pcg", 777);
    Rng* c = r->clone();
    for (int i=0; i<300; ++i) (void)r->next_u64();
    u64 v1 = r->next_u64();
    u64 v2 = c->next_u64();
    MONTE_REQUIRE(v1 != v2);
    delete r; delete c;
}

static void test_long_sequence_stats() {
    auto* r = make_rng("philox", 0x1234567890ABCDEFULL);
    RealVec samples;
    samples.reserve(20000);
    for (int i=0; i<20000; ++i) samples.push_back(r->next_f64());
    f64 m = math::mean(samples);
    f64 v = math::variance(samples);
    MONTE_REQUIRE_APPROX(m, 0.5, 0.01);
    MONTE_REQUIRE_APPROX(v, 1.0/12.0, 0.01);
    delete r;
}

void register_rng_tests() {
    register_test("rng/basic_uniform", test_basic_uniform);
    register_test("rng/different_engines", test_different_engines_independent);
    register_test("rng/reproducibility", test_reproducibility);
    register_test("rng/jump", test_jump_affects_stream);
    register_test("rng/clone", test_clone_independent);
    register_test("rng/long_stats", test_long_sequence_stats);
}

struct RngTestRegistrar { RngTestRegistrar() { register_rng_tests(); } } rng_reg;
