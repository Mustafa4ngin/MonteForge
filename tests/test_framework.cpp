#include "monteforge/types.hpp"
#include "test_framework.hpp"
#include <iostream>
#include <chrono>

int run_all_tests() {
    using namespace monteforge::test;
    auto& reg = get_registry();
    int total_assert = 0;
    int total_fail = 0;
    int total_tests = 0;

    auto start = std::chrono::steady_clock::now();

    for (auto& tc : reg) {
        total_tests++;
        tc.assertions = 0;
        tc.failures = 0;
        current_test() = &tc;
        try {
            tc.fn();
        } catch (const std::exception& ex) {
            tc.failures++;
            std::fprintf(stderr, "EXCEPTION in %s: %s\n", tc.name.c_str(), ex.what());
        }
        current_test() = nullptr;
        total_assert += tc.assertions;
        total_fail += tc.failures;
        if (tc.failures > 0) {
            std::fprintf(stderr, "  [FAIL] %s : %d failures / %d assertions\n", tc.name.c_str(), tc.failures, tc.assertions);
        }
    }

    auto end = std::chrono::steady_clock::now();
    double secs = std::chrono::duration<double>(end - start).count();

    std::cout << "\n=== MonteForge Test Summary ===\n";
    std::cout << "Tests run     : " << total_tests << "\n";
    std::cout << "Total assertions: " << total_assert << "\n";
    std::cout << "Failures      : " << total_fail << "\n";
    std::cout << "Time          : " << secs << " s\n";

    if (total_fail == 0) {
        std::cout << "0 FAIL ALL GREEN\n";
        return 0;
    } else {
        std::cout << total_fail << " FAIL\n";
        return 1;
    }
}

int main() {
    return run_all_tests();
}
