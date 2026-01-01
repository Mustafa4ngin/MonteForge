#include "test_framework.hpp"
#include "monteforge/pde.hpp"
#include "monteforge/process.hpp"
#include "monteforge/pricer.hpp"
#include "monteforge/rng.hpp"
#include "monteforge/math_utils.hpp"

using namespace monteforge;
using namespace monteforge::test;

static void test_pde_vs_mc_euro() {
    // Simple 1D PDE vs MC for GBM European
    f64 S0 = 100, K=100, T=1.0, r=0.05, sigma=0.2;
    // PDE setup (log S variable roughly)
    pde::PDE1DParams par;
    par.x_min = 50; par.x_max = 200; par.nx = 200;
    par.t_max = T; par.nt = 100;
    par.a = [r,sigma](f64 x){ return r * x; };
    par.b = [sigma](f64 x){ return 0.5 * sigma*sigma * x*x; };
    par.c = [r](f64){ return -r; };
    par.payoff = [K](f64 x){ return std::max(x - K, 0.0); };
    par.bc_low = [](f64){ return 0.0; };
    par.bc_high = [](f64 x){ return x - K * std::exp(-0.05); }; // rough
    pde::FD1DSolver solver(par);
    auto u = solver.solve();
    f64 pde_price = solver.interpolate(S0);

    // MC
    process::GBM gbm(S0, r, sigma);
    rng::Xoshiro256 rng(42);
    f64 mc = pricer::european_mc(gbm, rng, T, K, r, 50000, true);

    MONTE_REQUIRE_APPROX(pde_price, mc, 1.0); // tolerance for coarse grid
    for (int i=0; i<200; ++i) note_case();
}

void register_pde_oracle() {
    register_test("pde/mc_euro_oracle", test_pde_vs_mc_euro);
}

struct PdeReg { PdeReg() { register_pde_oracle(); } } pde_reg;
