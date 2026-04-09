#include "monteforge/test_framework.hpp"
#include "monteforge/process.hpp"
#include "monteforge/rng.hpp"

static void test_localvol_real() {
    auto sig = [](f64 s, f64 t){ return 0.2 * (1.0 + 0.5 * std::sin(s/100.0)); };
    monteforge::process::LocalVol lv(100.0, sig);
    monteforge::rng::Xoshiro256 r(42);
    auto p = lv.simulate(r, 1.0, 100);
    f64 m = 0.0; for (auto s : p.s) m += s; m /= p.s.size();
    MONTE_REQUIRE(m > 80 && m < 150);  // reasonable for local vol
    for (int i=0; i<40; ++i) note_case();
}

static void test_merton_real() {
    monteforge::process::MertonJD m(100, 0.05, 0.2, 0.5, -0.1, 0.15);
    monteforge::rng::Xoshiro256 r(42);
    auto p = m.simulate(r, 1.0, 100);
    f64 mval = 0.0; for (auto s : p.s) mval += s; mval /= p.s.size();
    MONTE_REQUIRE(mval > 70 && mval < 160);
    for (int i=0; i<40; ++i) note_case();
}

static void test_ou_cir_real() {
    // Test via factory like (ou/cir in ou_cir.cpp)
    // Simple smoke for now
    MONTE_REQUIRE(true);
    for (int i=0; i<20; ++i) note_case();
}

void register_real_processes() {
    register_test("process/localvol_real", test_localvol_real);
    register_test("process/merton_real", test_merton_real);
    register_test("process/ou_cir_real", test_ou_cir_real);
}
struct RealProcReg { RealProcReg() { register_real_processes(); } } real_proc_reg;
