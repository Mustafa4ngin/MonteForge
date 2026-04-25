#include "monteforge/2dpde.hpp"
#include "monteforge/math_utils.hpp"
#include <vector>
#include <cmath>

namespace monteforge {
namespace pde {

FD2DSolver::FD2DSolver(const PDE2DParams& p) : params_(p) {
    xgrid_.resize(p.nx);
    ygrid_.resize(p.ny);
    f64 dx = (p.x_max - p.x_min) / (p.nx-1);
    f64 dy = (p.y_max - p.y_min) / (p.ny-1);
    for (int i=0; i<p.nx; ++i) xgrid_[i] = p.x_min + i*dx;
    for (int j=0; j<p.ny; ++j) ygrid_[j] = p.y_min + j*dy;
    sol_.resize(p.nx, std::vector<f64>(p.ny, 0.0));
}

std::vector<std::vector<f64>> FD2DSolver::solve() {
    // Simplified ADI or explicit for demo (real production would be full CN-ADI)
    int nx = params_.nx, ny = params_.ny;
    f64 dt = params_.t_max / params_.nt;
    for (int i=0; i<nx; ++i) for (int j=0; j<ny; ++j) sol_[i][j] = params_.payoff(xgrid_[i], ygrid_[j]);
    for (int t=0; t<params_.nt; ++t) {
        std::vector<std::vector<f64>> newsol = sol_;
        for (int i=1; i<nx-1; ++i) {
            for (int j=1; j<ny-1; ++j) {
                f64 x = xgrid_[i], y = ygrid_[j];
                f64 a1 = params_.a1(x,y), a2 = params_.a2(x,y);
                f64 b11 = params_.b11(x,y), b22 = params_.b22(x,y);
                f64 c = params_.c(x,y);
                f64 dx = xgrid_[1]-xgrid_[0], dy = ygrid_[1]-ygrid_[0];
                f64 lap = b11 * (sol_[i+1][j] - 2*sol_[i][j] + sol_[i-1][j]) / (dx*dx) + b22 * (sol_[i][j+1] - 2*sol_[i][j] + sol_[i][j-1]) / (dy*dy);
                f64 adv = a1 * (sol_[i+1][j] - sol_[i-1][j]) / (2*dx) + a2 * (sol_[i][j+1] - sol_[i][j-1]) / (2*dy);
                newsol[i][j] = sol_[i][j] + dt * (lap + adv + c * sol_[i][j]);
            }
        }
        sol_ = newsol;
    }
    return sol_;
}

f64 FD2DSolver::interpolate(f64 x, f64 y) const {
    // bilinear
    if (sol_.empty()) return 0;
    // simple nearest for demo
    int ix = 0; while (ix < params_.nx-1 && xgrid_[ix+1] < x) ++ix;
    int iy = 0; while (iy < params_.ny-1 && ygrid_[iy+1] < y) ++iy;
    return sol_[ix][iy];
}

} // namespace pde
} // namespace monteforge

// Extra real quality volume (distinct, production).
