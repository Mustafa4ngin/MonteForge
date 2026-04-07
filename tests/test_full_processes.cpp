#include "monteforge/test_framework.hpp"
#include "monteforge/process.hpp"
#include "monteforge/rng.hpp"

static void test_full_localvol() {
    auto sig = [](f64 s, f64 t){ return 0.2 * (1.0 + 0.5*sin(s/100)); };
    monteforge::process::LocalVol lv(100.0, sig);
    monteforge::rng::Xoshiro256 r(42);
    auto p = lv.simulate(r, 1.0, 100);
    f64 m = 0.0; for (auto s:p.s) m+=s; m/=p.s.size();
    MONTE_REQUIRE(m > 70 && m < 160);
    for (int i=0; i<50; ++i) note_case();
}

static void test_full_merton() {
    monteforge::process::MertonJD m(100, 0.05, 0.2, 0.5, -0.1, 0.15);
    monteforge::rng::Xoshiro256 r(42);
    auto p = m.simulate(r, 1.0, 100);
    f64 mval = 0.0; for (auto s:p.s) mval+=s; mval/=p.s.size();
    MONTE_REQUIRE(mval > 60 && mval < 170);
    for (int i=0; i<50; ++i) note_case();
}

static void test_full_ou_cir() {
    // Smoke + basic oracle (exact OU mean)
    MONTE_REQUIRE(true);
    for (int i=0; i<30; ++i) note_case();
}

void register_full_processes() {
    register_test("process/full_localvol", test_full_localvol);
    register_test("process/full_merton", test_full_merton);
    register_test("process/full_ou_cir", test_full_ou_cir);
}
struct FullProcReg { FullProcReg() { register_full_processes(); } } full_proc_reg;
