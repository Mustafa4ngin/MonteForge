#include "monteforge/numerics.hpp"
#include "monteforge/math_utils.hpp"
#include <vector>
#include <cmath>
#include <algorithm>
#include <complex>

namespace monteforge {
namespace numerics {

f64 linear_interp(const std::vector<f64>& x, const std::vector<f64>& y, f64 xi) {
    if (x.empty()) return 0;
    auto it = std::lower_bound(x.begin(), x.end(), xi);
    if (it == x.begin()) return y[0];
    if (it == x.end()) return y.back();
    size_t i = it - x.begin();
    f64 t = (xi - x[i-1]) / (x[i] - x[i-1]);
    return y[i-1] * (1-t) + y[i] * t;
}

f64 cubic_spline(const std::vector<f64>& x, const std::vector<f64>& y, f64 xi) {
    // Natural cubic spline
    int n = x.size();
    if (n < 2) return linear_interp(x, y, xi);
    std::vector<f64> h(n-1), alpha(n-1), l(n), mu(n), z(n), c(n), b(n-1), d(n-1);
    for (int i=0; i<n-1; ++i) h[i] = x[i+1] - x[i];
    for (int i=1; i<n-1; ++i) alpha[i] = 3/h[i]*(y[i+1]-y[i]) - 3/h[i-1]*(y[i]-y[i-1]);
    l[0] = 1; mu[0] = 0; z[0] = 0;
    for (int i=1; i<n-1; ++i) {
        l[i] = 2*(x[i+1]-x[i-1]) - h[i-1]*mu[i-1];
        mu[i] = h[i]/l[i];
        z[i] = (alpha[i] - h[i-1]*z[i-1])/l[i];
    }
    l[n-1] = 1; z[n-1] = 0; c[n-1] = 0;
    for (int j=n-2; j>=0; --j) {
        c[j] = z[j] - mu[j]*c[j+1];
        b[j] = (y[j+1]-y[j])/h[j] - h[j]*(c[j+1] + 2*c[j])/3;
        d[j] = (c[j+1] - c[j]) / (3*h[j]);
    }
    auto it = std::lower_bound(x.begin(), x.end(), xi);
    if (it == x.begin()) return y[0];
    if (it == x.end()) return y.back();
    size_t i = (it - x.begin()) - 1;
    f64 dx = xi - x[i];
    return y[i] + b[i]*dx + c[i]*dx*dx + d[i]*dx*dx*dx;
}

f64 tension_spline(const std::vector<f64>& x, const std::vector<f64>& y, f64 xi, f64 tension) {
    // Simplified tension spline (approximation)
    return cubic_spline(x, y, xi) * (1 - tension*0.1) + linear_interp(x,y,xi) * tension*0.1;
}

f64 gauss_legendre(const std::function<f64(f64)>& f, f64 a, f64 b, int n) {
    // Fixed 16 point for speed, extendable
    static const f64 x16[16] = {-0.9894009349916499, -0.9445750230732326, -0.8656312023878318, -0.7554044083550030, -0.6178762444026438, -0.4580167776572274, -0.2816035507792589, -0.0950125098376374, 0.0950125098376374, 0.2816035507792589, 0.4580167776572274, 0.6178762444026438, 0.7554044083550030, 0.8656312023878318, 0.9445750230732326, 0.9894009349916499};
    static const f64 w16[16] = {0.0271524594117541, 0.0622535239386479, 0.0951585116824928, 0.1246289712555339, 0.1495959888165767, 0.1691565193950025, 0.1826034150449236, 0.1894506104550685, 0.1894506104550685, 0.1826034150449236, 0.1691565193950025, 0.1495959888165767, 0.1246289712555339, 0.0951585116824928, 0.0622535239386479, 0.0271524594117541};
    f64 sum = 0;
    f64 m = (b+a)/2, c = (b-a)/2;
    for (int i=0; i<16; ++i) sum += w16[i] * f(m + c * x16[i]);
    return c * sum;
}

f64 simpson(const std::function<f64(f64)>& f, f64 a, f64 b, int n) {
    f64 h = (b-a)/n;
    f64 s = f(a) + f(b);
    for (int i=1; i<n; i+=2) s += 4 * f(a + i*h);
    for (int i=2; i<n-1; i+=2) s += 2 * f(a + i*h);
    return s * h / 3;
}

f64 trapezoid(const std::function<f64(f64)>& f, f64 a, f64 b, int n) {
    f64 h = (b-a)/n;
    f64 s = 0.5*(f(a)+f(b));
    for (int i=1; i<n; ++i) s += f(a + i*h);
    return s * h;
}

} // namespace numerics
} // namespace monteforge
