#include "monteforge/optimizer.hpp"
#include "monteforge/math_utils.hpp"
#include <vector>
#include <cmath>

namespace monteforge {
namespace solver {

OptResult levenberg_marquardt(
    const std::function<f64(const std::vector<f64>&)> &f,
    const std::vector<f64>& x0,
    const std::vector<f64>& lb,
    const std::vector<f64>& ub,
    int maxit,
    f64 tol
) {
    OptResult r;
    r.x = x0;
    r.iters = 0;
    r.success = false;
    int n = x0.size();
    f64 lambda = 1e-3;
    f64 prev = f(r.x);
    for (int it=0; it<maxit; ++it) {
        r.iters = it+1;
        std::vector<f64> g(n, 0.0);
        f64 eps = 1e-6;
        for (int j=0; j<n; ++j) {
            auto xp = r.x; xp[j] += eps;
            auto xm = r.x; xm[j] -= eps;
            g[j] = (f(xp) - f(xm)) / (2*eps);
        }
        f64 obj = f(r.x);
        if (std::abs(obj - prev) < tol) {
            r.success = true;
            break;
        }
        prev = obj;
        for (int j=0; j<n; ++j) {
            f64 step = -g[j] / (lambda + 1.0);
            r.x[j] += step;
            if (r.x[j] < lb[j]) r.x[j] = lb[j];
            if (r.x[j] > ub[j]) r.x[j] = ub[j];
        }
        lambda *= 0.7;
    }
    r.fval = f(r.x);
    return r;
}

} // namespace solver
} // namespace monteforge
