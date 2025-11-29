#include "test_framework.hpp"
#include "monteforge/parallel.hpp"
#include "monteforge/rng.hpp"
#include <atomic>

using namespace monteforge;
using namespace monteforge::test;

static void test_thread_pool_basic() {
    parallel::ThreadPool pool(2);
    MONTE_REQUIRE(pool.size() >= 1);
    std::atomic<int> sum{0};
    for (int i=0; i<50; ++i) {
        pool.enqueue([&](){ sum += 1; });
        note_case();
    }
    // Wait for destructor to join workers
    // (destructor will wait)
}  // pool destructs here, workers finish


void register_parallel_tests() {
    register_test("parallel/pool", test_thread_pool_basic);
}

struct ParReg { ParReg() { register_parallel_tests(); } } par_reg;
