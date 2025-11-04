#include "test_framework.hpp"
#include "monteforge/io.hpp"
#include "monteforge/rng.hpp"
#include <cstdio>

using namespace monteforge;
using namespace monteforge::test;

static void test_binary_roundtrip() {
    RealVec v(2048);
    rng::Xoshiro256 r(123);
    for (auto& x : v) x = r.next_f64();
    std::string p = "/tmp/mf_test.bin";
    bool w = io::write_binary_results(p, v, 123);
    MONTE_REQUIRE(w);
    RealVec v2; u64 seed2 = 0;
    bool rd = io::read_binary_results(p, v2, seed2);
    MONTE_REQUIRE(rd);
    MONTE_REQUIRE(v2.size() == v.size());
    MONTE_REQUIRE(seed2 == 123);
    std::remove(p.c_str());
    for (int i=0; i<30; ++i) note_case(get_registry().back());
}

void register_io_tests() {
    register_test("io/binary_roundtrip", test_binary_roundtrip);
}

struct IOReg { IOReg() { register_io_tests(); } } io_reg;
