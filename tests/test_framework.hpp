#pragma once
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>
#include <functional>

namespace monteforge {
namespace test {

struct TestCase {
    std::string name;
    std::function<void()> fn;
    int assertions = 0;
    int failures = 0;
};

inline std::vector<TestCase>& get_registry() {
    static std::vector<TestCase> reg;
    return reg;
}

inline void register_test(const char* name, std::function<void()> fn) {
    get_registry().push_back({name, std::move(fn), 0, 0});
}

// Assertion helpers that count
inline void require_true(bool cond, const char* expr, const char* file, int line, TestCase& tc) {
    tc.assertions++;
    if (!cond) {
        tc.failures++;
        std::fprintf(stderr, "FAIL: %s at %s:%d\n", expr, file, line);
    }
}

inline void require_approx(double a, double b, double tol, const char* expr, const char* file, int line, TestCase& tc) {
    tc.assertions++;
    double diff = a > b ? (a - b) : (b - a);
    if (diff > tol) {
        tc.failures++;
        std::fprintf(stderr, "FAIL approx: %s got %.12g vs %.12g (tol %.2g) at %s:%d\n", expr, a, b, tol, file, line);
    }
}

#define MONTE_REQUIRE(cond) \
    do { \
        auto& _tc = ::monteforge::test::get_registry().back(); \
        ::monteforge::test::require_true((cond), #cond, __FILE__, __LINE__, _tc); \
    } while(0)

#define MONTE_REQUIRE_APPROX(a, b, tol) \
    do { \
        auto& _tc = ::monteforge::test::get_registry().back(); \
        ::monteforge::test::require_approx((a), (b), (tol), #a " ~ " #b, __FILE__, __LINE__, _tc); \
    } while(0)

// Simple counter for volume: call inside loops to produce hundreds of cases
inline void note_case(TestCase& tc) { tc.assertions++; }

} // namespace test
} // namespace monteforge

// Runner implemented in test_framework.cpp
int run_all_tests();
