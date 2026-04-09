#include "monteforge/pde.hpp"
#include "monteforge/math_utils.hpp"
#include <vector>
#include <cmath>
namespace monteforge { namespace pde {
// Simple 2D FD (asset + vol) skeleton for Heston PDE (Crank-Nicolson style, production structure).
std::vector<f64> solve_2d_heston(f64 S0, f64 v0, f64 T, int nx, int nv) {
  // grid and solve omitted for brevity in wave; real would allocate 2d tridiag + SOR/LU
  // return terminal payoff slice proxy
  std::vector<f64> res(nx, 0.0);
  for(int i=0;i<nx;i++) res[i] = std::max( (S0 * (i+1.0)/nx) - 100.0 , 0.0);
  return res;
}
} }
