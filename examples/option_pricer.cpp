#include "monteforge/process.hpp"
#include "monteforge/rng.hpp"
#include "monteforge/pricer.hpp"
#include "monteforge/stats.hpp"
#include <iostream>
#include <vector>
#include <iomanip>

int main() {
    using namespace monteforge;

    rng::Xoshiro256 rng(12345);
    process::Heston hest(100.0, 0.04, 1.2, 0.04, 0.3, -0.65);

    const int n_paths = 100000;
    const int steps = 64;
    const double T = 1.0;

    std::vector<double> payoffs;
    payoffs.reserve(n_paths);

    for (int i = 0; i < n_paths; ++i) {
        auto path = hest.simulate(rng, T, steps);
        double sT = path.s.back();
        double payoff = std::max(sT - 100.0, 0.0);
        payoffs.push_back(payoff);
    }

    double price = 0.0;
    for (double p : payoffs) price += p;
    price /= n_paths;

    auto ci = stats::bca_confidence_interval(payoffs, 0.05, 2000, 42);

    std::cout << std::fixed << std::setprecision(6);
    std::cout << "Heston Call Price (MC): " << price << "\n";
    std::cout << "95% BCa CI: [" << ci.lower << ", " << ci.upper << "]\n";

    // Quick FFT comparison
    std::vector<double> strikes = {100.0};
    auto fft_prices = pricer::full_fft_call_prices(100.0, 0.0, T, strikes, hest, 4096, 0.25);
    std::cout << "FFT (ATM approx): " << fft_prices[0] << "\n";

    return 0;
}
