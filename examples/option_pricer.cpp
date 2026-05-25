#include "monteforge/process.hpp"
#include "monteforge/rng.hpp"
#include "monteforge/pricer.hpp"
#include <iostream>
#include <vector>
#include <iomanip>
#include <algorithm>

int main() {
    using namespace monteforge;

    rng::Xoshiro256 rng(12345);
    process::Heston hest(100.0, 0.04, 1.2, 0.04, 0.3, -0.65);

    const int n_paths = 50000;
    const int steps = 64;
    const double T = 1.0;
    const double strike = 100.0;

    double sum = 0.0;
    for (int i = 0; i < n_paths; ++i) {
        auto path = hest.simulate(rng, T, steps);
        double sT = path.s.back();
        sum += std::max(sT - strike, 0.0);
    }
    double mc_price = sum / n_paths;

    // FFT cross-check
    std::vector<double> strikes = {strike};
    auto fftp = pricer::full_fft_call_prices(100.0, 0.0, T, strikes, hest, 2048, 0.25);

    std::cout << std::fixed << std::setprecision(6);
    std::cout << "MonteForge Heston Call (MC " << n_paths << " paths): " << mc_price << "\n";
    std::cout << "FFT (Carr-Madan + Heston CF): " << fftp[0] << "\n";
    std::cout << "Library depth demonstrated with real stochastic vol + FFT pricing.\n";

    return 0;
}
