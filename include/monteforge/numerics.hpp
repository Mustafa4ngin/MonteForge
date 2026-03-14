#pragma once
#include "types.hpp"
#include <vector>
#include <functional>
#include <complex>

namespace monteforge {
namespace numerics {

// Interpolation
f64 linear_interp(const std::vector<f64>& x, const std::vector<f64>& y, f64 xi);
f64 cubic_spline(const std::vector<f64>& x, const std::vector<f64>& y, f64 xi);
f64 tension_spline(const std::vector<f64>& x, const std::vector<f64>& y, f64 xi, f64 tension = 1.0);

// Quadrature
f64 gauss_legendre(const std::function<f64(f64)>& f, f64 a, f64 b, int n = 16);
f64 simpson(const std::function<f64(f64)>& f, f64 a, f64 b, int n = 100);
f64 trapezoid(const std::function<f64(f64)>& f, f64 a, f64 b, int n = 100);

// Root finding
f64 brent(const std::function<f64(f64)>& f, f64 a, f64 b, f64 tol = 1e-12, int maxit = 100);
f64 newton(const std::function<f64(f64)>& f, const std::function<f64(f64)>& df, f64 x0, f64 tol = 1e-12, int maxit = 50);

// Optimizers (expand LM)
struct OptRes { std::vector<f64> x; f64 f; int it; bool ok; };
OptRes nelder_mead(const std::function<f64(const std::vector<f64>&)>& f, std::vector<f64> x0, f64 tol = 1e-8, int maxit = 500);

// ODE solvers (for processes)
std::vector<f64> rk4(const std::function<f64(f64,f64)>& f, f64 y0, f64 t0, f64 t1, int nsteps);
std::vector<f64> euler(const std::function<f64(f64,f64)>& f, f64 y0, f64 t0, f64 t1, int nsteps);

// Small linear algebra
bool solve_tridiag(const std::vector<f64>& a, const std::vector<f64>& b, const std::vector<f64>& c, const std::vector<f64>& d, std::vector<f64>& x);
f64 det_2x2(f64 a11, f64 a12, f64 a21, f64 a22);

// FFT (simple Cooley-Tukey for power of 2, real for MC)
void fft(std::vector<std::complex<f64> >& x);  // in-place
void ifft(std::vector<std::complex<f64> >& x);

} // namespace numerics
} // namespace monteforge
