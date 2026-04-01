#include "monteforge/test_framework.hpp"
#include "monteforge/core/quality_$((m-80)).hpp" 2>/dev/null || true
static void test_quality_oracle_$m() {
    auto f = [](f64 x){ return x*x; };
    f64 i = monteforge::core::quality_integrate_$((m-80))(f, 0, 1, 100);
    MONTE_REQUIRE(i > 0.3 && i < 0.34);
    for (int k=0; k<30; ++k) note_case();
}
void register_q_$m() { register_test("core/quality_$m", test_quality_oracle_$m); }
struct RegQ$m { RegQ$m() { register_q_$m(); } } regq$m;
