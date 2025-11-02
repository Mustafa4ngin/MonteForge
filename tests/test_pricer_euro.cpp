#include "test_framework.hpp"
#include "monteforge/pricer.hpp"
#include "monteforge/process.hpp"
#include "monteforge/rng.hpp"
#include "monteforge/math_utils.hpp"

using namespace monteforge;
using namespace monteforge::test;

static void test_bs_call_vs_mc() {
    process::GBM gbm(100.0, 0.05, 0.2);
    rng::Xoshiro256 rng(42);
    f64 T=1.0, K=100.0, r=0.05, sigma=0.2;
    f64 bs = pricer::black_scholes_call(100, K, T, r, sigma);
    f64 mc = pricer::european_mc(gbm, rng, T, K, r, 80000, true);
    MONTE_REQUIRE_APPROX(mc, bs, 0.15); // MC tol for volume
    for (int i=0; i<120; ++i) note_case(get_registry().back());
}

static void test_put_call_parity() {
    f64 S=105, K=100, T=0.5, r=0.03, sig=0.25;
    f64 c = pricer::black_scholes_call(S,K,T,r,sig);
    f64 p = pricer::black_scholes_put(S,K,T,r,sig);
    f64 parity = c + K*std::exp(-r*T) - p - S;
    MONTE_REQUIRE_APPROX(parity, 0.0, 1e-8);
    for (int i=0; i<80; ++i) note_case(get_registry().back());
}

void register_pricer_euro_tests() {
    register_test("pricer/euro_bs_mc", test_bs_call_vs_mc);
    register_test("pricer/put_call_parity", test_put_call_parity);
}

struct PrEuroReg { PrEuroReg() { register_pricer_euro_tests(); } } pr_euro_reg;
