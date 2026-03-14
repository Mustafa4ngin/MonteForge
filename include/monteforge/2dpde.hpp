#pragma once
#include "types.hpp"
#include <vector>
#include <functional>

namespace monteforge {
namespace pde {

struct PDE2DParams {
    f64 x_min, x_max, y_min, y_max;
    int nx, ny;
    f64 t_max;
    int nt;
    std::function<f64(f64,f64)> a1, a2, b11, b12, b22, c;
    std::function<f64(f64,f64)> payoff;
};

class FD2DSolver {
public:
    FD2DSolver(const PDE2DParams& p);
    std::vector<std::vector<f64>> solve();
    f64 interpolate(f64 x, f64 y) const;
private:
    PDE2DParams params_;
    std::vector<f64> xgrid_, ygrid_;
    std::vector<std::vector<f64>> sol_;
};

} // namespace pde
} // namespace monteforge
