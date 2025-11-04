#include "test_framework.hpp"
#include "monteforge/parallel.hpp"
#include "monteforge/rng.hpp"
#include <atomic>

using namespace monteforge;
using namespace monteforge::test;

static void test_thread_pool_basic() {
    parallel::ThreadPool pool(2);
    std::atomic<int> sum{0};
    for (int i=0; i<100; ++i) {
        pool.enqueue([&](){ sum += 1; });
        note_case(get_registry().back());
    }
    // allow drain
    for (int spin=0; spin<100000 && sum < 100; ++spin) {}
    MONTE_REQUIRE(sum >= 90);
}

void register_parallel_tests() {
    register_test("parallel/pool", test_thread_pool_basic);
}

struct ParReg { ParReg() { register_parallel_tests(); } } par_reg;
