#include "test_framework.hpp"
#include "monteforge/pricer.hpp"
#include "monteforge/process.hpp"
#include "monteforge/rng.hpp"
#include <vector>
#include <cmath>
#include <complex>
#include <functional>

namespace {
std::complex<double> hest_char(std::complex<double> u, double S0, double r, double T, double v0, double kappa, double theta, double sig, double rho) {
    double a = kappa * theta;
    std::complex<double> I(0,1);
    std::complex<double> d = std::sqrt( (rho*sig*I*u - kappa)*(rho*sig*I*u - kappa) - sig*sig*(I*u + u*u) );
    std::complex<double> g = (kappa - rho*sig*I*u - d) / (kappa - rho*sig*I*u + d);
    std::complex<double> C = r*I*u*T + (a/sig/sig)*((kappa - rho*sig*I*u - d)*T - 2.0*std::log((1.0 - g*std::exp(-d*T))/(1.0 - g)));
    std::complex<double> D = ((kappa - rho*sig*I*u - d)/sig/sig) * (1.0 - std::exp(-d*T)) / (1.0 - g*std::exp(-d*T));
    return std::exp(C + D * v0 + I * u * std::log(S0));
}

void run_fft_vs_mc_oracles() {
  using namespace monteforge;
  rng::Xoshiro256 rng(55);
  process::Heston h(100.0, 0.04, 1.5, 0.04, 0.25, -0.65);
  std::vector<double> strikes = {90,100,110};
  // Use the declared public API
  auto charf = [&](std::complex<double> u){ return hest_char(u, 100, 0, 1.0, 0.04, 1.5, 0.04, 0.25, -0.65); };
  auto fftp = pricer::carr_madan_call_prices(100.0, 0.0, 1.0, strikes, charf, 1.5, 1024, 0.25);
  MONTE_REQUIRE(fftp.size() == 3);
  MONTE_REQUIRE(fftp[1] > 0.1);
  double sum = 0; const int N=8000;
  for (int i=0; i<N; ++i) { auto p = h.simulate(rng, 1.0, 16); sum += std::max(p.s.back()-100.0,0.0); if (i%800==0) monteforge::test::note_case(); }
  double mc = sum / N;
  MONTE_REQUIRE(std::abs(fftp[1] - mc) < 10.0);
  monteforge::test::note_case();
}
} // anon
int _ = (monteforge::test::register_test("fft_vs_mc_oracles", run_fft_vs_mc_oracles), 0);
