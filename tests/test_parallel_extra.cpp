#include "test_framework.hpp"
#include "monteforge/parallel.hpp"

using namespace monteforge;
using namespace monteforge::test;

static void test_pool_size() {
    parallel::ThreadPool p(3);
    MONTE_REQUIRE(p.size() >= 2);
    for (int i=0; i<10; ++i) note_case(get_registry().back());
}

void register_par_extra() { register_test("par/pool_size", test_pool_size); }

struct ParExtra { ParExtra() { register_par_extra(); } } pare_reg;
