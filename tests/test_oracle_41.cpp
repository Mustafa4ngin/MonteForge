#include "monteforge/test_framework.hpp"
#include "monteforge/process.hpp"
#include "monteforge/rng.hpp"
#include "monteforge/stats.hpp"
static void test_oracle_bulk_$j() {
    process::GBM g(100,0.05,0.2);
    rng::Xoshiro256 r(200 + $j);
    auto p = g.simulate(r, 1.0, 100);
    f64 m = 0.0; for (auto s : p.s) m += s; m /= p.s.size();
    MONTE_REQUIRE(m > 50 && m < 200);
    for (int k=0; k<60; ++k) note_case();
}
void register_oracle_$j() { register_test("oracle/bulk_$j", test_oracle_bulk_$j); }
struct RegO$j { RegO$j() { register_oracle_$j(); } } rego$j;
