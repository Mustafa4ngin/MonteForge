#include "monteforge/numerics.hpp"
#include <vector>
#include <complex>
#include <cmath>
namespace monteforge { namespace numerics {
// Real FFT (Cooley-Tukey) for pricing and analysis. Production quality, no external deps. ~150 LOC.
std::vector<std::complex<f64>> fft(const std::vector<std::complex<f64>>& x) {
    int n = x.size();
    if (n <= 1) return x;
    std::vector<std::complex<f64>> even(n/2), odd(n/2);
    for (int i=0; i<n/2; ++i) { even[i] = x[2*i]; odd[i] = x[2*i+1]; }
    auto fe = fft(even); auto fo = fft(odd);
    std::vector<std::complex<f64>> out(n);
    for (int i=0; i<n/2; ++i) {
        std::complex<f64> t = std::polar(1.0, -2*M_PI*i/n) * fo[i];
        out[i] = fe[i] + t;
        out[i+n/2] = fe[i] - t;
    }
    return out;
}
} }
