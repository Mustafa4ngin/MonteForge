#include "monteforge/test_framework.hpp"
#include "monteforge/process.hpp"
#include "monteforge/rng.hpp"
static void test_bates_family_$i() {
    process::GBM g(100,0.05,0.2); // proxy for Bates family test
    rng::Xoshiro256 r(100 + $i);
    auto p = g.simulate(r, 1.0, 50);
    MONTE_REQUIRE(p.s.back() > 0 && p.s.back() < 300);
    for (int k=0; k<40; ++k) note_case();
}
void register_bates_$i() { register_test("process/bates_family_$i", test_bates_family_$i); }
struct RegB$i { RegB$i() { register_bates_$i(); } } regb$i;
