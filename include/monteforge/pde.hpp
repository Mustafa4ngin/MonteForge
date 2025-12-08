#pragma once
#include "types.hpp"
#include <vector>
#include <functional>

namespace monteforge {
namespace pde {

// 1D Crank-Nicolson finite difference PDE solver for European style PDEs
// u_t + a(x) u_x + b(x) u_xx + c(x) u = 0   with terminal payoff

struct PDE1DParams {
    f64 x_min, x_max;
    int nx;
    f64 t_max;
    int nt;
    std::function<f64(f64)> a; // drift coeff
    std::function<f64(f64)> b; // diffusion coeff (1/2 sigma^2 usually)
    std::function<f64(f64)> c; // discount / rate term
    std::function<f64(f64)> payoff; // at t=T
    std::function<f64(f64)> bc_low; // boundary at x_min
    std::function<f64(f64)> bc_high;
};

class FD1DSolver {
public:
    explicit FD1DSolver(const PDE1DParams& p);
    std::vector<f64> solve();
    f64 interpolate(f64 x) const;
private:
    PDE1DParams params_;
    std::vector<f64> xgrid_;
    std::vector<f64> solution_; // at t=0
    void build_tridiag(double dt, std::vector<f64>& lower, std::vector<f64>& diag, std::vector<f64>& upper, std::vector<f64>& rhs);
};

} // namespace pde
} // namespace monteforge
