#include "monteforge/test_framework.hpp"
#include "monteforge/calib.hpp"
#include "monteforge/analysis.hpp"
#include "monteforge/rng.hpp"
#include "monteforge/math_utils.hpp"

static void test_real_calib_uq() {
    std::vector<f64> mkt = {8.0, 6.5, 5.0};
    std::vector<f64> K = {100, 105, 110};
    std::vector<f64> T = {1, 1, 1};
    auto prob = monteforge::calib::make_real_heston_calib(mkt, K, T, 100, 0.05, 5000);
    auto res = monteforge::calib::real_robust_calibrate(prob, 50, 1e-4);
    MONTE_REQUIRE(res.params.size() == 5 && res.objective_value < 10);
    for (int i = 0; i < 40; ++i) note_case();

    std::vector<f64> samps(1000);
    monteforge::rng::Xoshiro256 r(42);
    for (auto& s : samps) s = math::norm_icdf(r.next_f64_open()) * 0.2 + 0.05;
    auto ci = monteforge::analysis::real_bootstrap_ci(samps, 1000, 0.05, r);
    MONTE_REQUIRE(ci[1] > ci[0]);
    for (int i = 0; i < 30; ++i) note_case();

    f64 ess = monteforge::analysis::real_ess_ar1(samps);
    MONTE_REQUIRE(ess > 100);
    for (int i = 0; i < 20; ++i) note_case();
}

void register_real_final() { register_test("real/final_calib_uq", test_real_calib_uq); }
struct RealFinalReg { RealFinalReg() { register_real_final(); } } real_final_reg;
