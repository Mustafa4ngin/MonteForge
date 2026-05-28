#include "monteforge/process.hpp"
#include "monteforge/rng.hpp"
#include "monteforge/pricer.hpp"
#include "monteforge/fft_pricer.hpp"
#include <iostream>
#include <vector>
#include <iomanip>
#include <complex>
#include <functional>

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
    std::vector<double> strikes = {strike};
    auto charf = [](std::complex<double> u) -> std::complex<double> {
        double S0=100, r=0, T=1.0, v0=0.04, kappa=1.2, theta=0.04, sig=0.3, rho=-0.65;
        double a = kappa * theta; std::complex<double> I(0,1);
        std::complex<double> d = std::sqrt( (rho*sig*I*u - kappa)*(rho*sig*I*u - kappa) - sig*sig*(I*u + u*u) );
        std::complex<double> g = (kappa - rho*sig*I*u - d) / (kappa - rho*sig*I*u + d);
        std::complex<double> C = r*I*u*T + (a/sig/sig)*((kappa - rho*sig*I*u - d)*T - 2.0*std::log((1.0 - g*std::exp(-d*T))/(1.0 - g)));
        std::complex<double> D = ((kappa - rho*sig*I*u - d)/sig/sig) * (1.0 - std::exp(-d*T)) / (1.0 - g*std::exp(-d*T));
        return std::exp(C + D * v0 + I * u * std::log(S0));
    };
    auto fftp = pricer::carr_madan_call_prices(100.0, 0.0, T, strikes, charf, 1.5, 2048, 0.25);
    std::cout << std::fixed << std::setprecision(6);
    std::cout << "MonteForge Heston Call (MC " << n_paths << " paths): " << mc_price << "\n";
    std::cout << "FFT (Carr-Madan + Heston CF): " << fftp[0] << "\n";
    return 0;
}
