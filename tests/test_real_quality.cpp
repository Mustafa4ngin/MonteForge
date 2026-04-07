#include "monteforge/test_framework.hpp"
#include "monteforge/sensitivity.hpp"
#include "monteforge/analysis.hpp"
#include "monteforge/process.hpp"
#include "monteforge/rng.hpp"

static void test_real_adjoint_uq() {
    process::GBM g(100,0.05,0.2);
    rng::Xoshiro256 r(42);
    auto adj = sensitivity::full_adjoint_greeks([](f64 ST, const std::vector<f64>&){return max(ST-100,0.);}, g, r, 1.0, 50, 2000);
    MONTE_REQUIRE(adj.delta > 0.3 && adj.delta < 0.8);
    for(int i=0; i<40; ++i) note_case();

    std::vector<f64> samps(1000);
    for(auto& s: samps) s = math::norm_icdf(r.next_f64_open())*0.2 + 0.05;
    auto ci = analysis::full_bootstrap_ci(samps, 1000, 0.05, r);
    MONTE_REQUIRE(ci[1] > ci[0]);
    for(int i=0; i<30; ++i) note_case();

    f64 ess = analysis::full_ess_ar1(samps);
    MONTE_REQUIRE(ess > 100);
    for(int i=0; i<20; ++i) note_case();
}

void register_real_quality() { register_test("real/quality_adjoint_uq", test_real_adjoint_uq); }
struct RealQualReg { RealQualReg() { register_real_quality(); } } real_qual_reg;
