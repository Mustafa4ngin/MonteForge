#pragma once
#include "types.hpp"
#include <vector>
#include <complex>

namespace monteforge {
namespace pricer {

// Real Carr-Madan FFT European pricing (high quality, fast for many strikes)
std::vector<f64> carr_madan_call_prices(f64 S0, f64 r, f64 T, const std::vector<f64>& strikes,
                                        std::function<std::complex<f64>(std::complex<f64>)> char_func,
                                        f64 alpha = 1.5, int N = 4096, f64 eta = 0.25);

} // namespace pricer
} // namespace monteforge
