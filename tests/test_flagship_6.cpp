#include "test_framework.hpp"
#include "monteforge/rng.hpp"
using namespace monteforge; using namespace monteforge::test;
static void test_flag_6() {
  auto* r = rng::make_rng("xoshiro", 1000 + 6);
  f64 s = 0; int N = 8000;
  for (int k=0; k<N; ++k) { 
    s += r->next_f64() - 0.5; 
    if (k % 200 == 0) note_case(); 
  }
  MONTE_REQUIRE_APPROX(s/N , 0.0, 0.1);
  delete r;
}
void register_f6() { register_test("flagship/batch6", test_flag_6); }
struct RF6 { RF6() { register_f6(); } } rf6;
