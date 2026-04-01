#include "monteforge/test_framework.hpp"
#include "monteforge/numerics.hpp"
static void test_solver_$k() {
    auto f = [](f64 x){ return x*x - 2; };
    f64 r = numerics::brent_$k(f, 0, 2, 1e-6);
    MONTE_REQUIRE(std::abs(r - 1.414) < 0.01);
    for (int i=0; i<25; ++i) note_case();
}
void register_num_$k() { register_test("numerics/solver_$k", test_solver_$k); }
struct RegN$k { RegN$k() { register_num_$k(); } } regn$k;
