#include "test_framework.hpp"
#include "monteforge/qmc.hpp"

using namespace monteforge;
using namespace monteforge::test;

static void test_qmc_dim2_length() {
    auto p = qmc::halton_sequence(2, 256);
    MONTE_REQUIRE(p.size() == 512);
    for (int i=0; i<30; ++i) note_case(get_registry().back());
}

void register_qmc_extra() { register_test("qmc/halton_len", test_qmc_dim2_length); }

struct QmcExtra { QmcExtra() { register_qmc_extra(); } } qe_reg;
