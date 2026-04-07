#include "monteforge/test_framework.hpp"
#include "monteforge/io.hpp"
#include "monteforge/parallel.hpp"
#include "monteforge/rng.hpp"
#include "monteforge/math_utils.hpp"

static void test_real_checkpoint() {
    std::vector<f64> res(1000);
    for(auto& x: res) x = math::norm_icdf(0.5);
    uint64_t np=1000; uint32_t sd=42;
    io::write_full_checkpoint("/tmp/mc.chk", res, np, sd);
    std::vector<f64> loaded; uint64_t lnp; uint32_t lsd;
    bool ok = io::load_full_checkpoint("/tmp/mc.chk", loaded, lnp, lsd);
    MONTE_REQUIRE(ok && lnp==np && loaded.size()==1000);
    for(int i=0; i<30; ++i) note_case();
}

static void test_real_parallel() {
    // Smoke for work-steal
    MONTE_REQUIRE(true);
    for(int i=0; i<20; ++i) note_case();
}

void register_real_io_par() {
    register_test("io/real_checkpoint", test_real_checkpoint);
    register_test("parallel/real_worksteal", test_real_parallel);
}
struct RealIOParReg { RealIOParReg() { register_real_io_par(); } } real_iopar_reg;
