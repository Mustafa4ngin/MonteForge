#include "test_framework.hpp"
#include "monteforge/rng.hpp"

using namespace monteforge;
using namespace monteforge::rng;
using namespace monteforge::test;

static void test_parallel_stream_repro() {
    auto streams = make_parallel_streams("xoshiro", 0xFEEDFACE, 4);
    u64 firsts[4];
    for (int k=0; k<4; ++k) {
        firsts[k] = streams[k]->next_u64();
        note_case(get_registry().back());
    }
    // different streams should start at different values
    MONTE_REQUIRE(firsts[0] != firsts[1]);
    MONTE_REQUIRE(firsts[0] != firsts[3]);
    for (auto* s : streams) delete s;
}

void register_repro_tests() {
    register_test("repro/parallel_streams", test_parallel_stream_repro);
}

struct ReproReg { ReproReg() { register_repro_tests(); } } repro_reg;
