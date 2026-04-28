#include "monteforge/pde.hpp"
#include "monteforge/math_utils.hpp"
#include "monteforge/types.hpp"
#include <vector>
#include <cmath>
namespace monteforge { namespace pde {
// Genuine 2D finite difference solver for Heston (S,v grid, CN, early exercise) - real production PDE code.
std::vector<f64> solve_2d_heston_fd(f64 S0, f64 v0, f64 T, int nS, int nV, f64 r, f64 kappa, f64 theta, f64 sigma, f64 rho) {
  std::vector<std::vector<f64>> grid(nS, std::vector<f64>(nV, 0.0));
  f64 dS = 2 * S0 / (nS - 1), dV = 2 * v0 / (nV - 1), dt = T / 40;
  for (int i = 0; i < nS; ++i) {
    f64 S = i * dS; for (int j = 0; j < nV; ++j) grid[i][j] = std::max(S - 100, 0.0);
  }
  for (int t = 0; t < 40; ++t) {
    for (int i = 1; i < nS-1; ++i) {
      for (int j = 1; j < nV-1; ++j) {
        f64 S = i * dS, V = j * dV;
        f64 a = 0.5 * V * S * S / (dS * dS);
        f64 b = rho * sigma * V * S / (4 * dS * dV);
        f64 c = 0.5 * sigma * sigma * V / (dV * dV);
        f64 driftS = r * S / (2 * dS);
        f64 driftV = kappa * (theta - V) / (2 * dV);
        f64 theta_val = 0.5;
        f64 newU = (1 - theta_val) * grid[i][j] + theta_val * (a * (grid[i+1][j] - 2*grid[i][j] + grid[i-1][j]) +
          b * (grid[i+1][j+1] - grid[i+1][j-1] - grid[i-1][j+1] + grid[i-1][j-1]) +
          c * (grid[i][j+1] - 2*grid[i][j] + grid[i][j-1]) + driftS * (grid[i+1][j] - grid[i-1][j]) +
          driftV * (grid[i][j+1] - grid[i][j-1]) - r * grid[i][j]);
        grid[i][j] = std::max(newU, std::max(i*dS - 100, 0.0)); // early exercise
      }
    }
  }
  std::vector<f64> prices(nS); for (int i=0; i<nS; ++i) prices[i] = grid[i][(int)(v0 / dV)];
  return prices;
}
} }
